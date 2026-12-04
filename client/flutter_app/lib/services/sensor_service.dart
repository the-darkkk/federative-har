import 'dart:async';
import 'dart:collection';
import 'dart:math';

import 'package:flutter/foundation.dart';
import 'package:sensors_plus/sensors_plus.dart';

import 'package:flutter_app/core/native_har_bridge.dart';
import 'package:flutter_app/services/comm_logger.dart';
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

  /// One entry per accelerometer event: [ax, ay, az, gx, gy, gz]. The
  /// accelerometer drives the 50 Hz clock and each sample is paired with the
  /// latest gyroscope reading, so both sensors stay aligned sample by sample.
  final ListQueue<List<double>> _ringBuffer = ListQueue<List<double>>(windowSize + 4);
  final StepCounter _stepCounter = StepCounter();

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

  // Latest gyroscope reading in rad/s. Stays 0.0 until the first gyro event
  // so inference never blocks on a sensor that starts slightly later.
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
    _stepCounter.addSample(_magnitudeG, _predictedIndex, event.timestamp);

    if (_ringBuffer.length >= windowSize) {
      _ringBuffer.removeFirst();
    }
    _ringBuffer.addLast([_x, _y, _z, _gx, _gy, _gz]);
    _samplesSinceInfer++;
    if (_isRecording) _samplesSinceRecordStart++;

    var ranInference = false;
    if (_ringBuffer.length == windowSize && _samplesSinceInfer >= stride) {
      _samplesSinceInfer = 0;
      _runInference();
      ranInference = true;
    }

    final now = DateTime.now();
    if (ranInference || now.difference(_lastUiNotify).inMilliseconds >= 80) {
      _lastUiNotify = now;
      notifyListeners();
    }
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
