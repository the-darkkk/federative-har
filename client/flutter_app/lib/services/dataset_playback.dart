import 'dart:async';
import 'dart:io';

import 'package:flutter/foundation.dart';

import 'package:flutter_app/core/native_har_bridge.dart';
import 'package:flutter_app/services/comm_logger.dart';
import 'package:flutter_app/services/dataset_manager.dart';
import 'package:flutter_app/services/model_manager.dart';
import 'package:flutter_app/services/npz_loader.dart';

/// Steps through windows of an imported `.npz` shard and runs inference on
/// each one. `X` rows already hold the preprocessed a_mag features, so they go
/// straight to `fh_predict` (no `fh_preprocess_window`).
class DatasetPlayback extends ChangeNotifier {
  static const Duration autoAdvanceInterval = Duration(milliseconds: 1500);

  final NativeHarBridge bridge;
  final ModelManager modelManager;
  final DatasetManager datasetManager;
  final CommLogger logger;

  bool _active = false;
  String? _datasetName;
  NpzDataset? _dataset;
  bool _isLoading = false;
  String? _error;
  int _index = 0;
  Timer? _timer;

  int _predictedIndex = -1;
  List<double> _probabilities = List<double>.filled(HarConstants.outDim, 0.0);

  DatasetPlayback({
    required this.bridge,
    required this.modelManager,
    required this.datasetManager,
    required this.logger,
  }) {
    modelManager.addListener(_predictCurrent);
    datasetManager.addListener(_onDatasetsChanged);
  }

  bool get active => _active;

  /// Activates playback mode (loads a dataset lazily) or pauses it.
  set active(bool value) {
    if (_active == value) return;
    _active = value;
    if (value) {
      ensureLoaded();
    } else {
      pause();
    }
    notifyListeners();
  }

  void _onDatasetsChanged() {
    if (_active) ensureLoaded();
  }

  String? get datasetName => _datasetName;
  bool get hasDataset => _dataset != null;
  bool get isLoading => _isLoading;
  String? get error => _error;
  bool get isPlaying => _timer != null;
  int get index => _index;
  int get length => _dataset?.numSamples ?? 0;
  int get predictedIndex => _predictedIndex;
  List<double> get probabilities => List<double>.unmodifiable(_probabilities);
  double get confidence =>
      _predictedIndex >= 0 ? _probabilities[_predictedIndex] : 0.0;
  int get groundTruthIndex =>
      (_dataset != null && _index < length) ? _dataset!.labels[_index] : -1;
  bool get isMatch => _predictedIndex >= 0 && _predictedIndex == groundTruthIndex;

  /// Picks the dataset to play, falling back to the first available one.
  Future<void> ensureLoaded() async {
    final available = datasetManager.availableDatasets;
    if (available.isEmpty) {
      if (_datasetName != null) _clear();
      return;
    }
    if (_datasetName != null && available.any((d) => d.name == _datasetName)) {
      if (_dataset == null && !_isLoading) await select(_datasetName);
      return;
    }
    await select(datasetManager.selectedDataset?.name ?? available.first.name);
  }

  Future<void> select(String? name) async {
    if (name == null) return;
    DatasetInfo? info;
    for (final d in datasetManager.availableDatasets) {
      if (d.name == name) info = d;
    }
    if (info == null) return;

    pause();
    _datasetName = name;
    _dataset = null;
    _error = null;
    _isLoading = true;
    notifyListeners();

    try {
      final loaded = await NpzLoader.loadFile(File(info.path));
      if (_datasetName != name) return; // superseded by another selection
      _dataset = loaded;
      _index = 0;
      _predictCurrent();
    } catch (e) {
      _error = e.toString();
      logger.log('Playback: failed to load $name: $e');
    } finally {
      if (_datasetName == name) {
        _isLoading = false;
        notifyListeners();
      }
    }
  }

  void seek(int newIndex) {
    if (_dataset == null) return;
    final clamped = newIndex.clamp(0, length - 1);
    if (clamped == _index) return;
    _index = clamped;
    _predictCurrent();
  }

  void next() => seek(_index + 1);
  void previous() => seek(_index - 1);

  void togglePlay() => isPlaying ? pause() : play();

  void play() {
    if (_dataset == null || isPlaying) return;
    if (_index >= length - 1) seek(0);
    _timer = Timer.periodic(autoAdvanceInterval, (_) {
      if (_index >= length - 1) {
        pause();
      } else {
        next();
      }
    });
    notifyListeners();
  }

  void pause() {
    if (_timer == null) return;
    _timer!.cancel();
    _timer = null;
    notifyListeners();
  }

  void _clear() {
    pause();
    _datasetName = null;
    _dataset = null;
    _error = null;
    _index = 0;
    _predictedIndex = -1;
    _probabilities = List<double>.filled(HarConstants.outDim, 0.0);
    notifyListeners();
  }

  void _predictCurrent() {
    final ds = _dataset;
    final weights = modelManager.weights;
    if (ds == null || weights == null) {
      _predictedIndex = -1;
      notifyListeners();
      return;
    }
    final start = _index * HarConstants.inDim;
    final features = Float32List.sublistView(
      ds.flatX,
      start,
      start + HarConstants.inDim,
    );
    final probs = bridge.predict(weights, features);
    var best = 0;
    for (var i = 1; i < probs.length; i++) {
      if (probs[i] > probs[best]) best = i;
    }
    _probabilities = probs;
    _predictedIndex = best;
    notifyListeners();
  }

  @override
  void dispose() {
    _timer?.cancel();
    modelManager.removeListener(_predictCurrent);
    datasetManager.removeListener(_onDatasetsChanged);
    super.dispose();
  }
}
