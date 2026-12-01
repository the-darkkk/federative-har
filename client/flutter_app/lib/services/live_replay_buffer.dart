import 'dart:collection';
import 'dart:math';

import 'package:flutter/foundation.dart';

import 'package:flutter_app/core/native_har_bridge.dart';

/// Per-class FIFO buckets of preprocessed live windows used for on-device
/// fine-tuning. Training on several classes at once (instead of a single
/// passively captured one) prevents the model from collapsing onto one label.
class LiveReplayBuffer extends ChangeNotifier {
  static const int numClasses = HarConstants.outDim;
  static const int maxPerClass = 30;
  static const int minClassesToTrain = 2;

  final List<ListQueue<Float32List>> _buckets = List.generate(
    numClasses,
    (_) => ListQueue<Float32List>(maxPerClass),
  );

  void addWindow(int label, Float32List features) {
    _checkLabel(label);
    if (features.length != HarConstants.inDim) {
      throw ArgumentError(
        'Expected ${HarConstants.inDim} features, got ${features.length}',
      );
    }
    final bucket = _buckets[label];
    if (bucket.length >= maxPerClass) bucket.removeFirst();
    bucket.addLast(Float32List.fromList(features));
    notifyListeners();
  }

  int countForClass(int label) {
    _checkLabel(label);
    return _buckets[label].length;
  }

  Map<int, int> get classCounts => {
        for (var i = 0; i < numClasses; i++) i: _buckets[i].length,
      };

  int get populatedClassCount => _buckets.where((b) => b.isNotEmpty).length;

  int get totalWindows => _buckets.fold(0, (sum, b) => sum + b.length);

  /// Anti-collapse guardrail: require at least two distinct activities.
  bool get canTrain => populatedClassCount >= minClassesToTrain;

  void clearAll() {
    for (final b in _buckets) {
      b.clear();
    }
    notifyListeners();
  }

  void clearClass(int label) {
    _checkLabel(label);
    _buckets[label].clear();
    notifyListeners();
  }

  /// Concatenates all buckets and applies a deterministic Fisher-Yates
  /// shuffle to the (X, y) pairs.
  ({Float32List flatX, Int32List labels, int numSamples}) buildShuffledBatch([
    int seed = 42,
  ]) {
    final windows = <Float32List>[];
    final labels = <int>[];
    for (var c = 0; c < numClasses; c++) {
      for (final w in _buckets[c]) {
        windows.add(w);
        labels.add(c);
      }
    }

    final n = windows.length;
    final order = List<int>.generate(n, (i) => i);
    final rng = Random(seed);
    for (var i = n - 1; i > 0; i--) {
      final j = rng.nextInt(i + 1);
      final tmp = order[i];
      order[i] = order[j];
      order[j] = tmp;
    }

    const dim = HarConstants.inDim;
    final flatX = Float32List(n * dim);
    final outLabels = Int32List(n);
    for (var i = 0; i < n; i++) {
      final src = order[i];
      flatX.setRange(i * dim, (i + 1) * dim, windows[src]);
      outLabels[i] = labels[src];
    }
    return (flatX: flatX, labels: outLabels, numSamples: n);
  }

  static void _checkLabel(int label) {
    if (label < 0 || label >= numClasses) {
      throw RangeError.range(label, 0, numClasses - 1, 'label');
    }
  }
}
