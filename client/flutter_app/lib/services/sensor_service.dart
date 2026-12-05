import 'dart:async';
import 'dart:collection';
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:sensors_plus/sensors_plus.dart';

import 'package:flutter_app/core/native_har_bridge.dart';
import 'package:flutter_app/services/comm_logger.dart';
import 'package:flutter_app/services/imu_resampler.dart';
import 'package:flutter_app/services/live_replay_buffer.dart';
import 'package:flutter_app/services/model_manager.dart';
import 'package:flutter_app/services/step_counter.dart';

class SensorService extends ChangeNotifier {
  static const int windowSize = HarConstants.windowLen; // 128 synchronized samples
  static const int stride = 32; // 0.64s @ 50Hz
  static const int defaultRecordingTarget = 20;

  final NativeHarBridge bridge;
  final ModelManager modelManager;
  final CommLogger logger;
  final LiveReplayBuffer replayBuffer;

  /// One entry per 50 Hz grid frame: [ax, ay, az, gx, gy, gz]. Android treats
  /// the requested 20 ms period as a hint and often delivers 100-200 Hz, so
  /// events are resampled on their hardware timestamps by [_resampler]. That
  /// keeps a 128-frame window at 2.56 s, as in MotionSense, with the gyroscope
  /// interpolated at the same instants as the accelerometer.
  final ListQueue<List<double>> _ringBuffer = ListQueue<List<double>>(windowSize + 4);
  final StepCounter _stepCounter = StepCounter();
  final ImuResampler50Hz _resampler = ImuResampler50Hz();
  DateTime? _rateLogDue;

  StreamSubscription<AccelerometerEvent>? _sub;
  StreamSubscription<GyroscopeEvent>? _gyroSub;
  bool _isStreaming = false;
  String? _sensorError;
  String? _gyroError;
  bool _gyroSeen = false;

  double _x = 0.0;
  double _y = 0.0;
  double _z = 0.0;
  double _magnitudeG = 0.0;

  // Latest raw gyroscope reading in rad/s, for display. The model input uses
  // the resampled values; both stay 0.0 until the first gyro event so
  // inference never blocks on a sensor that starts slightly later.
  double _gx = 0.0;
  double _gy = 0.0;
  double _gz = 0.0;

  int _samplesSinceInfer = 0;
  DateTime _lastUiNotify = DateTime.fromMillisecondsSinceEpoch(0);

  bool _isRecording = false;
  int _recordingLabel = 0;
  int _recordedInSession = 0;
  int _recordingTarget = defaultRecordingTarget;
  int _samplesSinceRecordStart = 0;

  int _predictedIndex = -1;
  List<double> _probabilities = List<double>.filled(HarConstants.outDim, 0.0);

  SensorService({
    required this.bridge,
    required this.modelManager,
    required this.logger,
    LiveReplayBuffer? replayBuffer,
  }) : replayBuffer = replayBuffer ?? LiveReplayBuffer();

  bool get isStreaming => _isStreaming;
  String? get sensorError => _sensorError;
  int get bufferFill => _ringBuffer.length;
  double get x => _x;
  double get y => _y;
  double get z => _z;
  double get magnitudeG => _magnitudeG;
  double get gx => _gx;
  double get gy => _gy;
  double get gz => _gz;
  double get gyroMagnitude => sqrt(_gx * _gx + _gy * _gy + _gz * _gz);
  bool get gyroSeen => _gyroSeen;
  String? get gyroError => _gyroError;

  /// Measured hardware event rates in Hz (0 until two events have arrived).
  double get accelRateHz => _resampler.accelRate.rateHz;
  double get gyroRateHz => _resampler.gyroRate.rateHz;
  int get predictedIndex => _predictedIndex;
  String get predictedLabel =>
      (_predictedIndex >= 0 && _predictedIndex < HarConstants.classNames.length)
          ? HarConstants.classNames[_predictedIndex]
          : 'Buffering...';
  double get confidence => (_predictedIndex >= 0) ? _probabilities[_predictedIndex] : 0.0;
  List<double> get probabilities => List<double>.unmodifiable(_probabilities);
  int get stepCount => _stepCounter.stepCount;
  bool get isRecording => _isRecording;
  int get recordingLabel => _recordingLabel;
  int get recordedInSession => _recordedInSession;
  int get recordingTarget => _recordingTarget;

  void start() {
    if (_isStreaming) return;
    _sensorError = null;
    _resampler.reset();
    _rateLogDue = DateTime.now().add(const Duration(seconds: 3));
    try {
      _sub = accelerometerEventStream(
        samplingPeriod: const Duration(milliseconds: 20),
      ).listen(
        _onSensorEvent,
        onError: (Object err) {
          _sensorError = err.toString();
          _isStreaming = false;
          logger.log('Accelerometer stream error: $err');
          notifyListeners();
        },
      );
      _isStreaming = true;
      notifyListeners();
    } catch (e) {
      _sensorError = e.toString();
      _isStreaming = false;
      logger.log('Failed to start accelerometer: $e');
      notifyListeners();
      return;
    }
    _startGyroscope();
  }

  void _startGyroscope() {
    _gyroError = null;
    try {
      _gyroSub = gyroscopeEventStream(
        samplingPeriod: const Duration(milliseconds: 20),
      ).listen(
        _onGyroEvent,
        onError: (Object err) {
          _gyroError = err.toString();
          logger.log('Gyroscope stream error: $err (rotation features stay 0)');
          notifyListeners();
        },
      );
    } catch (e) {
      _gyroError = e.toString();
      logger.log('Failed to start gyroscope: $e (rotation features stay 0)');
    }
  }

  void stop() {
    _sub?.cancel();
    _sub = null;
    _gyroSub?.cancel();
    _gyroSub = null;
    _isStreaming = false;
    notifyListeners();
  }

  void _onGyroEvent(GyroscopeEvent event) {
    _gx = event.x;
    _gy = event.y;
    _gz = event.z;
    _gyroSeen = true;
    _resampler.addGyro(event.timestamp.microsecondsSinceEpoch, event.x, event.y, event.z);
  }

  /// Records the next [targetWindows] live windows into [replayBuffer] under
  /// [label]. Only windows made entirely of samples captured after this call
  /// are used, so motion from before pressing Record is not mislabeled.
  void startRecording(int label, {int targetWindows = defaultRecordingTarget}) {
    RangeError.checkValueInInterval(label, 0, HarConstants.outDim - 1, 'label');
    if (targetWindows <= 0) {
      throw ArgumentError.value(targetWindows, 'targetWindows', 'must be > 0');
    }
    if (!_isStreaming) start();
    _isRecording = true;
    _recordingLabel = label;
    _recordingTarget = targetWindows;
    _recordedInSession = 0;
    _samplesSinceRecordStart = 0;
    logger.log(
      'Recording $targetWindows windows of ${HarConstants.classNames[label]}',
    );
    notifyListeners();
  }

  void stopRecording() {
    if (!_isRecording) return;
    _isRecording = false;
    logger.log(
      'Recording stopped: $_recordedInSession/$_recordingTarget windows of '
      '${HarConstants.classNames[_recordingLabel]}',
    );
    notifyListeners();
  }

  void resetSteps() {
    _stepCounter.reset();
    notifyListeners();
  }

  void _onSensorEvent(AccelerometerEvent event) {
    _x = event.x;
    _y = event.y;
    _z = event.z;
    _magnitudeG =
        sqrt(_x * _x + _y * _y + _z * _z) / HarConstants.gravityMs2;

    final frames = _resampler.addAccel(
      event.timestamp.microsecondsSinceEpoch,
      event.x,
      event.y,
      event.z,
    );
    var ranInference = false;
    for (final f in frames) {
      if (_addFrame(f)) ranInference = true;
    }

    final now = DateTime.now();
    final due = _rateLogDue;
    if (due != null && now.isAfter(due)) {
      _rateLogDue = null;
      logger.log(
        'Sensor rates: accelerometer ${accelRateHz.toStringAsFixed(0)} Hz, '
        'gyroscope ${gyroRateHz.toStringAsFixed(0)} Hz, resampled to 50 Hz',
      );
    }
    if (ranInference || now.difference(_lastUiNotify).inMilliseconds >= 80) {
      _lastUiNotify = now;
      notifyListeners();
    }
  }

  /// Pushes one 50 Hz frame into the step counter and the window buffer.
  /// Returns true when it completed a stride and ran inference.
  bool _addFrame(ImuFrame f) {
    final magG = sqrt(f.ax * f.ax + f.ay * f.ay + f.az * f.az) /
        HarConstants.gravityMs2;
    _stepCounter.addSample(
      magG,
      _predictedIndex,
      DateTime.fromMicrosecondsSinceEpoch(f.timestampUs),
    );

    if (_ringBuffer.length >= windowSize) {
      _ringBuffer.removeFirst();
    }
    _ringBuffer.addLast([f.ax, f.ay, f.az, f.gx, f.gy, f.gz]);
    _samplesSinceInfer++;
    if (_isRecording) _samplesSinceRecordStart++;

    if (_ringBuffer.length == windowSize && _samplesSinceInfer >= stride) {
      _samplesSinceInfer = 0;
      _runInference();
      return true;
    }
    return false;
  }

  void _runInference() {
    final accel = List<double>.filled(windowSize * 3, 0.0);
    final gyro = List<double>.filled(windowSize * 3, 0.0);
    var idx = 0;
    for (final sample in _ringBuffer) {
      accel[idx] = sample[0];
      accel[idx + 1] = sample[1];
      accel[idx + 2] = sample[2];
      gyro[idx] = sample[3];
      gyro[idx + 1] = sample[4];
      gyro[idx + 2] = sample[5];
      idx += 3;
    }

    final features = bridge.preprocessImuWindow(
      accel,
      gyro,
      windowLen: windowSize,
    );

    if (_isRecording && _samplesSinceRecordStart >= windowSize) {
      replayBuffer.addWindow(_recordingLabel, features);
      _recordedInSession++;
      if (_recordedInSession >= _recordingTarget) stopRecording();
    }

    final weights = modelManager.weights;
    if (weights == null) return;
    final probs = bridge.predict(weights, features);
    var bestIdx = 0;
    var bestVal = probs[0];
    for (var i = 1; i < probs.length; i++) {
      if (probs[i] > bestVal) {
        bestVal = probs[i];
        bestIdx = i;
      }
    }

    _probabilities = probs;
    _predictedIndex = bestIdx;
  }

  @override
  void dispose() {
    _sub?.cancel();
    _gyroSub?.cancel();
    super.dispose();
  }
}
