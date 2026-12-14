import 'dart:convert';
import 'dart:io';
import 'dart:math';

import 'package:crypto/crypto.dart';
import 'package:file_picker/file_picker.dart';
import 'package:flutter/foundation.dart';
import 'package:path_provider/path_provider.dart';

import 'package:flutter_app/core/native_har_bridge.dart';
import 'package:flutter_app/services/comm_logger.dart';

/// SHA-256 hex of float32 weights as little-endian bytes, the same bytes the
/// server stores in model_vN.bin, so the digests match the server database.
String weightsSha256(Float32List weights) => sha256
    .convert(
      weights.buffer.asUint8List(weights.offsetInBytes, weights.lengthInBytes),
    )
    .toString();

/// Builds the JSON-serialisable report of one local training run. The PC side
/// (analytics/run_benchmarks.py --device-json) uses it to re-run the same
/// training on x86-64 and compare features, probabilities and weights.
Map<String, Object?> buildTrainingReport({
  required DateTime timestampUtc,
  required String appVersion,
  required int baseModelVersion,
  required String inputMode,
  required String datasetName,
  required String datasetSha256,
  required int numSamples,
  required int batchSize,
  required int epochs,
  required double learningRate,
  required int shuffleSeed,
  required Float32List initialWeights,
  required TrainTaskResult result,
}) {
  final d = result.diagnostics;
  final w0 = initialWeights;
  final w1 = result.updatedWeights;
  var sq = 0.0;
  for (var i = 0; i < w0.length; i++) {
    final diff = w1[i] - w0[i];
    sq += diff * diff;
  }

  Map<String, double?> perClass(List<double?>? values) => {
    for (var k = 0; k < HarConstants.outDim; k++) '$k': values?[k],
  };

  List<List<double>> rows(Float32List flat, int width) => [
    for (var r = 0; r < flat.length ~/ width; r++)
      [for (var c = 0; c < width; c++) flat[r * width + c]],
  ];

  return {
    'report_version': 1,
    'timestamp_utc': timestampUtc.toIso8601String(),
    'platform': 'android',
    'os_version': Platform.operatingSystemVersion,
    'dart_runtime': Platform.version,
    'app_version': appVersion,
    'base_model_version': baseModelVersion,
    'input_mode': inputMode,
    'dataset_name': datasetName,
    'dataset_sha256': datasetSha256,
    'num_samples': numSamples,
    'batch_size': batchSize,
    'epochs': epochs,
    'learning_rate': learningRate,
    'shuffle': {
      'algorithm': 'lcg32_fisher_yates',
      'seed': shuffleSeed & 0xFFFFFFFF,
      'note':
          'state = state * 1664525 + 1013904223 mod 2^32; '
          'for i = n-1..1: j = next() % (i + 1); one generator for all epochs',
    },
    'initial_weights_sha256': weightsSha256(w0),
    'final_weights_sha256': weightsSha256(w1),
    'weight_delta_l2_norm': sqrt(sq),
    'pre_train_accuracy': result.preAcc,
    'post_train_accuracy': result.postAcc,
    'final_loss': result.finalLoss,
    'per_class_accuracy_before': perClass(d?.perClassAccuracyBefore),
    'per_class_accuracy_after': perClass(d?.perClassAccuracyAfter),
    'inference_time_ms': d?.inferenceTimeMs,
    'train_time_ms': result.trainTimeMs,
    'batch_latency_ms': {
      if (d != null)
        for (final e in d.batchLatencyMs.entries)
          '${e.key}': {
            'train_batch_ms': e.value.trainBatchMs,
            'predict_ms': e.value.predictMs,
          },
    },
    'imu_preprocess_parity': {
      'windows': ImuParityWindows.count,
      'seed': ImuParityWindows.seed,
      'accel': '(u - 0.5) * 4.0 g, 128 x 3 per window',
      'gyro': '(u - 0.5) * 6.0 rad/s, 128 x 3 per window, drawn after accel',
      'accel_scale_to_g': 1.0,
      'gyro_scale_to_rads': 1.0,
    },
    'imu_preprocess_parity_features': d == null
        ? null
        : rows(d.parityFeatures, HarConstants.inDim),
    'parity_probabilities': d == null
        ? null
        : rows(d.parityProbabilities, HarConstants.outDim),
    'initial_weights': List<double>.from(w0),
    'final_weights': List<double>.from(w1),
  };
}

/// Holds the latest training report and persists it to the app documents
/// directory, so it survives restarts until the next training run.
class TrainingReportStore extends ChangeNotifier {
  static const String _fileName = 'last_training_report.json';

  final CommLogger logger;
  Map<String, Object?>? _latest;
  String? _latestJson;

  TrainingReportStore({required this.logger});

  bool get hasReport => _latestJson != null;
  Map<String, Object?>? get latest => _latest;
  String? get json => _latestJson;

  Future<File> _file() async {
    final dir = await getApplicationDocumentsDirectory();
    return File('${dir.path}/$_fileName');
  }

  Future<void> init() async {
    try {
      final f = await _file();
      if (!await f.exists()) return;
      final text = await f.readAsString();
      _latest = (jsonDecode(text) as Map).cast<String, Object?>();
      _latestJson = text;
      notifyListeners();
    } catch (e) {
      logger.log('Could not load the last training report: $e');
    }
  }

  Future<void> record(Map<String, Object?> report) async {
    _latest = report;
    _latestJson = jsonEncode(report);
    notifyListeners();
    try {
      await (await _file()).writeAsString(_latestJson!, flush: true);
    } catch (e) {
      logger.log('Could not persist the training report: $e');
    }
  }

  String suggestedFileName() {
    final ts =
        (_latest?['timestamp_utc'] as String?) ??
        DateTime.now().toUtc().toIso8601String();
    final compact = ts.replaceAll(RegExp(r'[-:]'), '').split('.').first;
    return 'android_training_report_$compact.json';
  }

  /// Opens the system save dialog. Returns the saved path, or null if the
  /// user cancelled or there is no report.
  Future<String?> saveWithDialog() async {
    final text = _latestJson;
    if (text == null) return null;
    final path = await FilePicker.platform.saveFile(
      dialogTitle: 'Save training report',
      fileName: suggestedFileName(),
      type: FileType.custom,
      allowedExtensions: const ['json'],
      bytes: Uint8List.fromList(utf8.encode(text)),
    );
    if (path != null) logger.log('Saved training report to $path');
    return path;
  }
}
