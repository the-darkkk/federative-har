import 'dart:ffi';
import 'dart:io';
import 'dart:math';
import 'dart:typed_data';

import 'package:ffi/ffi.dart';

// C function signatures
typedef _FhWeightsLenC = Int32 Function(
  Int32 inDim,
  Int32 hidDim,
  Int32 outDim,
);
typedef _FhWeightsLenDart = int Function(int inDim, int hidDim, int outDim);

typedef _FhInitWeightsC = Void Function(
  Pointer<Float> weights,
  Int32 inDim,
  Int32 hidDim,
  Int32 outDim,
  Uint32 seed,
);
typedef _FhInitWeightsDart = void Function(
  Pointer<Float> weights,
  int inDim,
  int hidDim,
  int outDim,
  int seed,
);

typedef _FhIntGetterC = Int32 Function();
typedef _FhIntGetterDart = int Function();

typedef _FhPreprocessImuWindowC = Void Function(
  Pointer<Float> rawAccelXyz,
  Pointer<Float> rawGyroXyz,
  Pointer<Float> outFeatures,
  Int32 windowLen,
  Float accelScaleToG,
  Float gyroScaleToRads,
);
typedef _FhPreprocessImuWindowDart = void Function(
  Pointer<Float> rawAccelXyz,
  Pointer<Float> rawGyroXyz,
  Pointer<Float> outFeatures,
  int windowLen,
  double accelScaleToG,
  double gyroScaleToRads,
);

typedef _FhPredictC = Void Function(
  Pointer<Float> weights,
  Pointer<Float> features,
  Pointer<Float> probsOut,
  Int32 inDim,
  Int32 hidDim,
  Int32 outDim,
);
typedef _FhPredictDart = void Function(
  Pointer<Float> weights,
  Pointer<Float> features,
  Pointer<Float> probsOut,
  int inDim,
  int hidDim,
  int outDim,
);

typedef _FhTrainBatchC = Float Function(
  Pointer<Float> weights,
  Pointer<Float> x,
  Pointer<Int32> y,
  Int32 batchSize,
  Int32 inDim,
  Int32 hidDim,
  Int32 outDim,
  Float lr,
);
typedef _FhTrainBatchDart = double Function(
  Pointer<Float> weights,
  Pointer<Float> x,
  Pointer<Int32> y,
  int batchSize,
  int inDim,
  int hidDim,
  int outDim,
  double lr,
);

class HarConstants {
  /// Synchronized accelerometer + gyroscope samples per window (2.56 s at 50 Hz).
  static const int windowLen = 128;

  /// Features per window from fh_extract_features_imu (model input size):
  /// 16 |a| statistics, 3 gravity direction, 12 gyroscope.
  static const int inDim = 31;
  static const int hidDim = 64;
  static const int outDim = 6;

  /// 31 * 64 + 64 + 64 * 6 + 6 = 2438 floats (9752 bytes).
  static const int weightsCount =
      inDim * hidDim + hidDim + hidDim * outDim + outDim;
  static const int weightsByteSize = weightsCount * 4;
  static const double gravityMs2 = 9.80665;

  /// Android m/s^2 -> g in the iOS sign convention of the MotionSense
  /// training data. Android reports +9.81 on z for a phone lying face up,
  /// iOS (and the dataset) reports -1 g, so the sign is flipped. Only the
  /// gravity-direction features (16..18) depend on it.
  static const double androidAccelScaleToG = -1.0 / gravityMs2;

  /// sensors_plus reports the gyroscope in rad/s, same axes and sign as iOS.
  static const double gyroScaleToRads = 1.0;
  static const List<String> classNames = [
    'Downstairs',
    'Upstairs',
    'Walking',
    'Jogging',
    'Sitting',
    'Standing',
  ];
}

/// The 32-bit LCG used by the C core (fh_init_weights):
/// state = state * 1664525 + 1013904223 (mod 2^32).
///
/// Training shuffles with it instead of dart:math Random, so that
/// analytics/run_benchmarks.py can replay the exact batch order on a PC from
/// the recorded seed and compare the resulting weights element by element.
class PortableLcg {
  int _state;

  PortableLcg(int seed) : _state = seed & 0xFFFFFFFF;

  int nextUint32() {
    _state = (_state * 1664525 + 1013904223) & 0xFFFFFFFF;
    return _state;
  }

  /// Uniform double in [0, 1).
  double nextUnit() => nextUint32() / 4294967296.0;

  /// In-place Fisher-Yates: for i = n-1 down to 1, swap i with next() % (i+1).
  void shuffle(List<int> list) {
    for (var i = list.length - 1; i > 0; i--) {
      final j = nextUint32() % (i + 1);
      final tmp = list[i];
      list[i] = list[j];
      list[j] = tmp;
    }
  }
}

/// Deterministic synthetic IMU windows for the cross-platform parity check.
///
/// Draws from [PortableLcg] seeded with [seed]: for each window, 128 x 3
/// accelerometer values (u - 0.5) * 4.0 (g), then 128 x 3 gyroscope values
/// (u - 0.5) * 6.0 (rad/s), rounded to float32. Preprocess them with scales
/// 1.0 / 1.0. analytics/run_benchmarks.py generates the same windows.
class ImuParityWindows {
  static const int count = 32;
  static const int seed = 42;

  final List<Float32List> accel;
  final List<Float32List> gyro;

  ImuParityWindows._(this.accel, this.gyro);

  factory ImuParityWindows.generate() {
    final rng = PortableLcg(seed);
    const n = HarConstants.windowLen * 3;
    final accel = <Float32List>[];
    final gyro = <Float32List>[];
    for (var w = 0; w < count; w++) {
      final a = Float32List(n);
      for (var i = 0; i < n; i++) {
        a[i] = (rng.nextUnit() - 0.5) * 4.0;
      }
      final g = Float32List(n);
      for (var i = 0; i < n; i++) {
        g[i] = (rng.nextUnit() - 0.5) * 6.0;
      }
      accel.add(a);
      gyro.add(g);
    }
    return ImuParityWindows._(accel, gyro);
  }
}

class TrainTaskParams {
  final Float32List initialWeights;
  final Float32List flatX;
  final Int32List labels;
  final int numSamples;
  final int inDim;
  final int hidDim;
  final int outDim;
  final int epochs;
  final int batchSize;
  final double learningRate;
  final int seed;

  /// Also measure per-class accuracy, latencies and the IMU parity check.
  final bool collectDiagnostics;

  const TrainTaskParams({
    required this.initialWeights,
    required this.flatX,
    required this.labels,
    required this.numSamples,
    this.inDim = HarConstants.inDim,
    this.hidDim = HarConstants.hidDim,
    this.outDim = HarConstants.outDim,
    required this.epochs,
    this.batchSize = 32,
    this.learningRate = 0.05,
    this.seed = 42,
    this.collectDiagnostics = false,
  });
}

/// Extra measurements for the exportable training report.
class TrainDiagnostics {
  /// Accuracy per class on the training windows; null for absent classes.
  final List<double?> perClassAccuracyBefore;
  final List<double?> perClassAccuracyAfter;

  /// Forward pass over all training windows with the final weights.
  final double inferenceTimeMs;

  /// Batch size -> median ms of one fh_train_batch call and of predicting
  /// that many windows with fh_predict.
  final Map<int, ({double trainBatchMs, double predictMs})> batchLatencyMs;

  /// [ImuParityWindows.count] x inDim features from fh_preprocess_imu_window.
  final Float32List parityFeatures;

  /// fh_predict(final weights, parity features): count x outDim.
  final Float32List parityProbabilities;

  const TrainDiagnostics({
    required this.perClassAccuracyBefore,
    required this.perClassAccuracyAfter,
    required this.inferenceTimeMs,
    required this.batchLatencyMs,
    required this.parityFeatures,
    required this.parityProbabilities,
  });
}

class TrainTaskResult {
  final Float32List updatedWeights;
  final double preAcc;
  final double postAcc;
  final double finalLoss;
  final double trainTimeMs;
  final TrainDiagnostics? diagnostics;

  const TrainTaskResult({
    required this.updatedWeights,
    required this.preAcc,
    required this.postAcc,
    required this.finalLoss,
    required this.trainTimeMs,
    this.diagnostics,
  });
}

/// Top-level isolate entry point. Receives only transferable typed-data/primitive fields
/// and opens its own DynamicLibrary handle inside the worker isolate.
TrainTaskResult runTrainingIsolate(TrainTaskParams params) {
  final bridge = NativeHarBridge();
  final wLen = params.initialWeights.length;
  final wPtr = calloc<Float>(wLen);

  try {
    wPtr.asTypedList(wLen).setAll(0, params.initialWeights);
    final before = bridge._evaluateDetailed(wPtr, params.flatX, params.labels);

    final loop = bridge._trainLoop(
      wPtr,
      params.flatX,
      params.labels,
      epochs: params.epochs,
      batchSize: params.batchSize,
      lr: params.learningRate,
      seed: params.seed,
    );

    final sw = Stopwatch()..start();
    final after = bridge._evaluateDetailed(wPtr, params.flatX, params.labels);
    sw.stop();
    final updatedWeights = Float32List.fromList(wPtr.asTypedList(wLen));

    TrainDiagnostics? diagnostics;
    if (params.collectDiagnostics) {
      final parityFeatures = bridge._parityFeatures();
      diagnostics = TrainDiagnostics(
        perClassAccuracyBefore: before.perClass,
        perClassAccuracyAfter: after.perClass,
        inferenceTimeMs: sw.elapsedMicroseconds / 1000.0,
        batchLatencyMs: bridge._measureBatchLatency(
          params.initialWeights,
          params.flatX,
          params.labels,
          params.learningRate,
        ),
        parityFeatures: parityFeatures,
        parityProbabilities: bridge._predictMany(wPtr, parityFeatures),
      );
    }

    return TrainTaskResult(
      updatedWeights: updatedWeights,
      preAcc: before.accuracy,
      postAcc: after.accuracy,
      finalLoss: loop.finalLoss,
      trainTimeMs: loop.trainTimeMs,
      diagnostics: diagnostics,
    );
  } finally {
    calloc.free(wPtr);
  }
}

class TrainResult {
  final double preAcc;
  final double postAcc;
  final double finalLoss;
  final double trainTimeMs;
  final Float32List updatedWeights;

  const TrainResult({
    required this.preAcc,
    required this.postAcc,
    required this.finalLoss,
    required this.trainTimeMs,
    required this.updatedWeights,
  });
}

class NativeHarBridge {
  late final DynamicLibrary _lib;
  late final _FhWeightsLenDart _weightsLen;
  late final _FhInitWeightsDart _initWeights;
  late final _FhPreprocessImuWindowDart _preprocessImuWindow;
  late final _FhPredictDart _predict;
  late final _FhTrainBatchDart _trainBatch;

  /// Feature count reported by the loaded library (fh_feature_dim).
  late final int featureDim;

  /// Raw window length reported by the loaded library (fh_window_len).
  late final int windowLen;

  NativeHarBridge({String? libraryPath}) {
    _lib = _openLibrary(libraryPath);
    _weightsLen = _lib
        .lookup<NativeFunction<_FhWeightsLenC>>('fh_weights_len')
        .asFunction();
    _initWeights = _lib
        .lookup<NativeFunction<_FhInitWeightsC>>('fh_init_weights')
        .asFunction();
    _preprocessImuWindow = _lib
        .lookup<NativeFunction<_FhPreprocessImuWindowC>>(
          'fh_preprocess_imu_window',
        )
        .asFunction();
    _predict = _lib
        .lookup<NativeFunction<_FhPredictC>>('fh_predict')
        .asFunction();
    _trainBatch = _lib
        .lookup<NativeFunction<_FhTrainBatchC>>('fh_train_batch')
        .asFunction();

    final _FhIntGetterDart featureDimFn = _lib
        .lookup<NativeFunction<_FhIntGetterC>>('fh_feature_dim')
        .asFunction();
    final _FhIntGetterDart windowLenFn = _lib
        .lookup<NativeFunction<_FhIntGetterC>>('fh_window_len')
        .asFunction();
    featureDim = featureDimFn();
    windowLen = windowLenFn();
    if (featureDim != HarConstants.inDim ||
        windowLen != HarConstants.windowLen) {
      throw StateError(
        'Native core reports feature_dim=$featureDim, window_len=$windowLen; '
        'app expects ${HarConstants.inDim} and ${HarConstants.windowLen}. '
        'Rebuild libfederative_har.',
      );
    }
  }

  static DynamicLibrary _openLibrary(String? libraryPath) {
    if (libraryPath != null) {
      return DynamicLibrary.open(libraryPath);
    }
    if (Platform.isAndroid || Platform.isLinux) {
      return DynamicLibrary.open('libfederative_har.so');
    }
    if (Platform.isWindows) {
      final candidates = [
        'federative_har.dll',
        '../../core/build/federative_har.dll',
      ];
      for (final candidate in candidates) {
        if (File(candidate).existsSync()) {
          return DynamicLibrary.open(candidate);
        }
      }
      return DynamicLibrary.open('federative_har.dll');
    }
    if (Platform.isMacOS || Platform.isIOS) {
      return DynamicLibrary.open('libfederative_har.dylib');
    }
    throw UnsupportedError('Unsupported platform: ${Platform.operatingSystem}');
  }

  int weightsLen({
    int inDim = HarConstants.inDim,
    int hidDim = HarConstants.hidDim,
    int outDim = HarConstants.outDim,
  }) {
    return _weightsLen(inDim, hidDim, outDim);
  }

  Float32List initWeights({
    int inDim = HarConstants.inDim,
    int hidDim = HarConstants.hidDim,
    int outDim = HarConstants.outDim,
    int seed = 42,
  }) {
    final len = weightsLen(inDim: inDim, hidDim: hidDim, outDim: outDim);
    final ptr = calloc<Float>(len);
    try {
      _initWeights(ptr, inDim, hidDim, outDim, seed);
      return Float32List.fromList(ptr.asTypedList(len));
    } finally {
      calloc.free(ptr);
    }
  }

  /// Converts [windowLen] synchronized interleaved accelerometer and
  /// gyroscope samples ([x0, y0, z0, x1, ...]) into [featureDim] features
  /// via fh_preprocess_imu_window in C.
  Float32List preprocessImuWindow(
    List<double> rawAccelXyz,
    List<double> rawGyroXyz, {
    int windowLen = HarConstants.windowLen,
    double accelScaleToG = HarConstants.androidAccelScaleToG,
    double gyroScaleToRads = HarConstants.gyroScaleToRads,
  }) {
    final count = windowLen * 3;
    if (rawAccelXyz.length != count || rawGyroXyz.length != count) {
      throw ArgumentError(
        'Expected $count accel and $count gyro floats, got '
        '${rawAccelXyz.length} and ${rawGyroXyz.length}',
      );
    }
    final accelPtr = calloc<Float>(count);
    final gyroPtr = calloc<Float>(count);
    final outPtr = calloc<Float>(featureDim);
    try {
      accelPtr.asTypedList(count).setAll(0, rawAccelXyz);
      gyroPtr.asTypedList(count).setAll(0, rawGyroXyz);
      _preprocessImuWindow(
        accelPtr,
        gyroPtr,
        outPtr,
        windowLen,
        accelScaleToG,
        gyroScaleToRads,
      );
      return Float32List.fromList(outPtr.asTypedList(featureDim));
    } finally {
      calloc.free(accelPtr);
      calloc.free(gyroPtr);
      calloc.free(outPtr);
    }
  }

  List<double> predict(
    Float32List weights,
    Float32List features, {
    int inDim = HarConstants.inDim,
    int hidDim = HarConstants.hidDim,
    int outDim = HarConstants.outDim,
  }) {
    final wPtr = calloc<Float>(weights.length);
    final fPtr = calloc<Float>(features.length);
    final pPtr = calloc<Float>(outDim);
    try {
      wPtr.asTypedList(weights.length).setAll(0, weights);
      fPtr.asTypedList(features.length).setAll(0, features);
      _predict(wPtr, fPtr, pPtr, inDim, hidDim, outDim);
      return List<double>.from(pPtr.asTypedList(outDim));
    } finally {
      calloc.free(wPtr);
      calloc.free(fPtr);
      calloc.free(pPtr);
    }
  }

  double trainBatch(
    Float32List weights,
    Float32List xBatch,
    Int32List yBatch,
    int batchSize, {
    int inDim = HarConstants.inDim,
    int hidDim = HarConstants.hidDim,
    int outDim = HarConstants.outDim,
    double lr = 0.05,
  }) {
    final wPtr = calloc<Float>(weights.length);
    final xPtr = calloc<Float>(xBatch.length);
    final yPtr = calloc<Int32>(yBatch.length);
    try {
      wPtr.asTypedList(weights.length).setAll(0, weights);
      xPtr.asTypedList(xBatch.length).setAll(0, xBatch);
      yPtr.asTypedList(yBatch.length).setAll(0, yBatch);
      final loss = _trainBatch(
        wPtr,
        xPtr,
        yPtr,
        batchSize,
        inDim,
        hidDim,
        outDim,
        lr,
      );
      weights.setAll(0, wPtr.asTypedList(weights.length));
      return loss;
    } finally {
      calloc.free(wPtr);
      calloc.free(xPtr);
      calloc.free(yPtr);
    }
  }

  double evaluateAccuracy(
    Pointer<Float> wPtr,
    Float32List flatFeatures,
    Int32List labels, {
    int inDim = HarConstants.inDim,
    int hidDim = HarConstants.hidDim,
    int outDim = HarConstants.outDim,
  }) {
    final n = labels.length;
    if (n == 0) return 0.0;
    final fPtr = calloc<Float>(inDim);
    final pPtr = calloc<Float>(outDim);
    try {
      final fView = fPtr.asTypedList(inDim);
      final pView = pPtr.asTypedList(outDim);
      var correct = 0;
      for (var i = 0; i < n; i++) {
        fView.setRange(0, inDim, flatFeatures, i * inDim);
        _predict(wPtr, fPtr, pPtr, inDim, hidDim, outDim);
        var bestIdx = 0;
        var bestVal = pView[0];
        for (var k = 1; k < outDim; k++) {
          if (pView[k] > bestVal) {
            bestVal = pView[k];
            bestIdx = k;
          }
        }
        if (bestIdx == labels[i]) {
          correct++;
        }
      }
      return correct / n;
    } finally {
      calloc.free(fPtr);
      calloc.free(pPtr);
    }
  }

  /// Runs shuffled mini-batch SGD for [epochs] on flat [features] ([N * inDim]) and [labels] ([N]).
  /// Safe to invoke inside `Isolate.run(...)`.
  TrainResult trainEpochs({
    required Float32List initialWeights,
    required Float32List flatFeatures,
    required Int32List labels,
    required int epochs,
    int batchSize = 32,
    double lr = 0.05,
    int seed = 42,
  }) {
    final wLen = initialWeights.length;
    final wPtr = calloc<Float>(wLen);
    try {
      wPtr.asTypedList(wLen).setAll(0, initialWeights);
      final preAcc = evaluateAccuracy(wPtr, flatFeatures, labels);
      final loop = _trainLoop(
        wPtr,
        flatFeatures,
        labels,
        epochs: epochs,
        batchSize: batchSize,
        lr: lr,
        seed: seed,
      );
      final postAcc = evaluateAccuracy(wPtr, flatFeatures, labels);
      return TrainResult(
        preAcc: preAcc,
        postAcc: postAcc,
        finalLoss: loop.finalLoss,
        trainTimeMs: loop.trainTimeMs,
        updatedWeights: Float32List.fromList(wPtr.asTypedList(wLen)),
      );
    } finally {
      calloc.free(wPtr);
    }
  }

  /// Mini-batch SGD on [wPtr] in place. Each epoch shuffles the window order
  /// with [PortableLcg] seeded once with [seed] (the generator carries over
  /// between epochs), then feeds consecutive batches to fh_train_batch.
  ({double finalLoss, double trainTimeMs}) _trainLoop(
    Pointer<Float> wPtr,
    Float32List flatX,
    Int32List labels, {
    required int epochs,
    required int batchSize,
    required double lr,
    required int seed,
  }) {
    const inDim = HarConstants.inDim;
    const hidDim = HarConstants.hidDim;
    const outDim = HarConstants.outDim;
    final n = labels.length;
    final xBatchPtr = calloc<Float>(batchSize * inDim);
    final yBatchPtr = calloc<Int32>(batchSize);
    try {
      final xBatchView = xBatchPtr.asTypedList(batchSize * inDim);
      final yBatchView = yBatchPtr.asTypedList(batchSize);
      final rng = PortableLcg(seed);
      final indices = List<int>.generate(n, (i) => i);
      final sw = Stopwatch()..start();
      var finalEpochLoss = 0.0;

      for (var epoch = 0; epoch < epochs; epoch++) {
        rng.shuffle(indices);
        var epochLossSum = 0.0;
        var numBatches = 0;
        for (var start = 0; start < n; start += batchSize) {
          final bs = min(batchSize, n - start);
          for (var b = 0; b < bs; b++) {
            final idx = indices[start + b];
            xBatchView.setRange(b * inDim, (b + 1) * inDim, flatX, idx * inDim);
            yBatchView[b] = labels[idx];
          }
          epochLossSum += _trainBatch(
            wPtr,
            xBatchPtr,
            yBatchPtr,
            bs,
            inDim,
            hidDim,
            outDim,
            lr,
          );
          numBatches++;
        }
        finalEpochLoss = epochLossSum / max(1, numBatches);
      }
      sw.stop();
      return (
        finalLoss: finalEpochLoss,
        trainTimeMs: sw.elapsedMicroseconds / 1000.0,
      );
    } finally {
      calloc.free(xBatchPtr);
      calloc.free(yBatchPtr);
    }
  }

  /// Overall and per-class accuracy (null for classes with no windows).
  ({double accuracy, List<double?> perClass}) _evaluateDetailed(
    Pointer<Float> wPtr,
    Float32List flatX,
    Int32List labels,
  ) {
    const inDim = HarConstants.inDim;
    const outDim = HarConstants.outDim;
    final n = labels.length;
    final correct = List<int>.filled(outDim, 0);
    final total = List<int>.filled(outDim, 0);
    final fPtr = calloc<Float>(inDim);
    final pPtr = calloc<Float>(outDim);
    try {
      final fView = fPtr.asTypedList(inDim);
      final pView = pPtr.asTypedList(outDim);
      for (var i = 0; i < n; i++) {
        fView.setRange(0, inDim, flatX, i * inDim);
        _predict(wPtr, fPtr, pPtr, inDim, HarConstants.hidDim, outDim);
        var best = 0;
        for (var k = 1; k < outDim; k++) {
          if (pView[k] > pView[best]) best = k;
        }
        final y = labels[i];
        if (y >= 0 && y < outDim) {
          total[y]++;
          if (best == y) correct[y]++;
        }
      }
    } finally {
      calloc.free(fPtr);
      calloc.free(pPtr);
    }
    final sumCorrect = correct.fold<int>(0, (a, b) => a + b);
    return (
      accuracy: n == 0 ? 0.0 : sumCorrect / n,
      perClass: List<double?>.generate(
        outDim,
        (k) => total[k] == 0 ? null : correct[k] / total[k],
      ),
    );
  }

  /// Median latency of one fh_train_batch call (on a copy of [weights]) and
  /// of fh_predict over the same windows, for batch sizes 32..256 that fit.
  Map<int, ({double trainBatchMs, double predictMs})> _measureBatchLatency(
    Float32List weights,
    Float32List flatX,
    Int32List labels,
    double lr, {
    int repeats = 15,
  }) {
    const inDim = HarConstants.inDim;
    const hidDim = HarConstants.hidDim;
    const outDim = HarConstants.outDim;
    const sizes = [32, 64, 128, 256];
    final n = labels.length;
    final out = <int, ({double trainBatchMs, double predictMs})>{};
    final maxSize = sizes.where((s) => s <= n).fold<int>(0, max);
    if (maxSize == 0) return out;

    final wPtr = calloc<Float>(weights.length);
    final xPtr = calloc<Float>(maxSize * inDim);
    final yPtr = calloc<Int32>(maxSize);
    final pPtr = calloc<Float>(outDim);
    try {
      xPtr.asTypedList(maxSize * inDim).setRange(0, maxSize * inDim, flatX);
      yPtr.asTypedList(maxSize).setRange(0, maxSize, labels);
      final wView = wPtr.asTypedList(weights.length);
      for (final s in sizes.where((s) => s <= n)) {
        final train = <double>[];
        final pred = <double>[];
        for (var r = 0; r < repeats; r++) {
          wView.setAll(0, weights);
          final sw = Stopwatch()..start();
          _trainBatch(wPtr, xPtr, yPtr, s, inDim, hidDim, outDim, lr);
          sw.stop();
          train.add(sw.elapsedMicroseconds / 1000.0);

          wView.setAll(0, weights);
          sw
            ..reset()
            ..start();
          for (var i = 0; i < s; i++) {
            _predict(wPtr, xPtr + i * inDim, pPtr, inDim, hidDim, outDim);
          }
          sw.stop();
          pred.add(sw.elapsedMicroseconds / 1000.0);
        }
        out[s] = (trainBatchMs: _median(train), predictMs: _median(pred));
      }
    } finally {
      calloc.free(wPtr);
      calloc.free(xPtr);
      calloc.free(yPtr);
      calloc.free(pPtr);
    }
    return out;
  }

  /// fh_preprocess_imu_window on [ImuParityWindows] with scales 1.0 / 1.0.
  Float32List _parityFeatures() {
    final windows = ImuParityWindows.generate();
    final out = Float32List(ImuParityWindows.count * featureDim);
    for (var w = 0; w < ImuParityWindows.count; w++) {
      final f = preprocessImuWindow(
        windows.accel[w],
        windows.gyro[w],
        accelScaleToG: 1.0,
        gyroScaleToRads: 1.0,
      );
      out.setRange(w * featureDim, (w + 1) * featureDim, f);
    }
    return out;
  }

  /// Class probabilities for each row of [flatFeatures] ([N * inDim]).
  Float32List _predictMany(Pointer<Float> wPtr, Float32List flatFeatures) {
    const inDim = HarConstants.inDim;
    const outDim = HarConstants.outDim;
    final n = flatFeatures.length ~/ inDim;
    final out = Float32List(n * outDim);
    final fPtr = calloc<Float>(inDim);
    final pPtr = calloc<Float>(outDim);
    try {
      final fView = fPtr.asTypedList(inDim);
      final pView = pPtr.asTypedList(outDim);
      for (var i = 0; i < n; i++) {
        fView.setRange(0, inDim, flatFeatures, i * inDim);
        _predict(wPtr, fPtr, pPtr, inDim, HarConstants.hidDim, outDim);
        out.setRange(i * outDim, (i + 1) * outDim, pView);
      }
    } finally {
      calloc.free(fPtr);
      calloc.free(pPtr);
    }
    return out;
  }

  static double _median(List<double> values) {
    final s = [...values]..sort();
    final m = s.length ~/ 2;
    return s.length.isOdd ? s[m] : (s[m - 1] + s[m]) / 2;
  }
}
