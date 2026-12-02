import 'dart:convert';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:http/http.dart' as http;

import 'package:flutter_app/core/native_har_bridge.dart';
import 'package:flutter_app/services/comm_logger.dart';
import 'package:flutter_app/services/model_manager.dart';

/// Response of `GET /api/v1/round/status`.
class RoundStatus {
  final int targetVersion;
  final int acceptedClients;
  final int minClients;
  final double secondsRemaining;

  const RoundStatus({
    required this.targetVersion,
    required this.acceptedClients,
    required this.minClients,
    required this.secondsRemaining,
  });

  factory RoundStatus.fromJson(Map<String, dynamic> json) => RoundStatus(
    targetVersion: (json['target_version'] as num).toInt(),
    acceptedClients: (json['accepted_clients'] as num).toInt(),
    minClients: (json['min_clients'] as num).toInt(),
    secondsRemaining: (json['seconds_remaining'] as num).toDouble(),
  );

  /// e.g. `Round v11: 1/3 clients (22s remaining)`
  String get summary =>
      'Round v$targetVersion: $acceptedClients/$minClients clients '
      '(${secondsRemaining.ceil()}s remaining)';
}

/// One entry of `GET /api/v1/models/history`.
class ModelHistoryEntry {
  final int version;
  final String sha256;
  final int participantsCount;
  final int totalSamples;
  final double? avgLocalLoss; // null for v0 (no client updates)
  final double? valAccuracy; // 0.0..1.0, null if not evaluated
  final DateTime createdAt; // local time

  const ModelHistoryEntry({
    required this.version,
    required this.sha256,
    required this.participantsCount,
    required this.totalSamples,
    required this.avgLocalLoss,
    required this.valAccuracy,
    required this.createdAt,
  });

  factory ModelHistoryEntry.fromJson(Map<String, dynamic> json) =>
      ModelHistoryEntry(
        version: (json['version'] as num).toInt(),
        sha256: json['sha256'] as String,
        participantsCount: (json['participants_count'] as num).toInt(),
        totalSamples: (json['total_samples'] as num).toInt(),
        // v0 is stored with a 0.0 placeholder; no clients trained it.
        avgLocalLoss: ((json['participants_count'] as num?) ?? 0) > 0
            ? (json['avg_local_loss'] as num?)?.toDouble()
            : null,
        valAccuracy: (json['val_accuracy'] as num?)?.toDouble(),
        createdAt: parseServerTimestamp(json['created_at'] as String),
      );

  /// The server stores naive UTC timestamps; treat a missing zone as UTC.
  static DateTime parseServerTimestamp(String raw) {
    final hasZone = RegExp(r'(Z|[+-]\d{2}:?\d{2})$').hasMatch(raw);
    return DateTime.parse(hasZone ? raw : '${raw}Z').toLocal();
  }
}

class FlApiClient {
  final ModelManager modelManager;
  final CommLogger logger;
  final http.Client _httpClient;

  FlApiClient({
    required this.modelManager,
    required this.logger,
    http.Client? httpClient,
  }) : _httpClient = httpClient ?? http.Client();

  Future<bool> checkHealthAndSync([String? overrideServerUrl]) async {
    if (overrideServerUrl != null && overrideServerUrl.trim().isNotEmpty) {
      await modelManager.setServerUrl(overrideServerUrl);
    }

    final baseUrl = modelManager.serverUrl;
    logger.log('Connecting to $baseUrl');

    try {
      final healthResp = await _httpClient
          .get(Uri.parse('$baseUrl/api/v1/health'))
          .timeout(const Duration(seconds: 8));

      if (healthResp.statusCode != 200) {
        logger.log('Health check failed: HTTP ${healthResp.statusCode}');
        return false;
      }

      final healthJson = jsonDecode(healthResp.body) as Map<String, dynamic>;
      logger.log(
        'Connected to $baseUrl (db=${healthJson['database_backend']}, server_v=${healthJson['current_model_version']})',
      );

      final latestResp = await _httpClient
          .get(Uri.parse('$baseUrl/api/v1/model/latest'))
          .timeout(const Duration(seconds: 8));

      if (latestResp.statusCode != 200) {
        logger.log(
          'Failed to fetch model metadata: HTTP ${latestResp.statusCode}',
        );
        return false;
      }

      final meta = jsonDecode(latestResp.body) as Map<String, dynamic>;
      final serverVersion = meta['version'] as int;
      final serverSha = meta['sha256'] as String;
      final expectedBytes = (meta['weights_count'] as int) * 4;
      final localDesc = modelManager.source == 'server'
          ? 'v${modelManager.version}'
          : 'none (local_init v0)';

      logger.log('Local model: $localDesc | Server latest: v$serverVersion');

      final needsDownload =
          modelManager.source != 'server' ||
          modelManager.version != serverVersion ||
          modelManager.sha256 != serverSha;

      if (!needsDownload) {
        logger.log(
          'Model v$serverVersion is already up to date (SHA-256 matched)',
        );
        return true;
      }

      final weightsResp = await _httpClient
          .get(Uri.parse('$baseUrl/api/v1/model/latest/weights'))
          .timeout(const Duration(seconds: 15));

      if (weightsResp.statusCode != 200) {
        logger.log(
          'Failed to download weights: HTTP ${weightsResp.statusCode}',
        );
        return false;
      }

      final rawBytes = weightsResp.bodyBytes;
      if (rawBytes.lengthInBytes != expectedBytes ||
          rawBytes.lengthInBytes != HarConstants.weightsByteSize) {
        logger.log(
          'Weight size mismatch: got ${rawBytes.lengthInBytes}, expected $expectedBytes',
        );
        return false;
      }

      final actualSha = sha256.convert(rawBytes).toString();
      if (actualSha != serverSha) {
        logger.log('SHA-256 verification failed for v$serverVersion');
        return false;
      }

      await modelManager.saveServerModel(
        rawBytes: rawBytes,
        version: serverVersion,
        sha256Hex: actualSha,
      );

      logger.log(
        'Downloaded model v$serverVersion (${rawBytes.lengthInBytes} bytes, SHA-256 OK)',
      );
      return true;
    } catch (e) {
      logger.log('Sync error ($baseUrl): $e');
      return false;
    }
  }

  /// Fetches the active round status. Returns null on any network/HTTP error
  /// (not logged, since this is polled every few seconds).
  Future<RoundStatus?> fetchRoundStatus(String serverUrl) async {
    try {
      final resp = await _httpClient
          .get(Uri.parse('$serverUrl/api/v1/round/status'))
          .timeout(const Duration(seconds: 5));
      if (resp.statusCode != 200) return null;
      return RoundStatus.fromJson(
        jsonDecode(resp.body) as Map<String, dynamic>,
      );
    } catch (_) {
      return null;
    }
  }

  /// Fetches all aggregated model versions (ascending). Throws on failure.
  Future<List<ModelHistoryEntry>> fetchModelHistory(String serverUrl) async {
    try {
      final resp = await _httpClient
          .get(Uri.parse('$serverUrl/api/v1/models/history'))
          .timeout(const Duration(seconds: 8));
      if (resp.statusCode != 200) {
        throw http.ClientException('HTTP ${resp.statusCode}');
      }
      final list =
          (jsonDecode(resp.body) as List<dynamic>)
              .map((e) => ModelHistoryEntry.fromJson(e as Map<String, dynamic>))
              .toList()
            ..sort((a, b) => a.version.compareTo(b.version));
      logger.log('Fetched model history: ${list.length} versions');
      return list;
    } catch (e) {
      logger.log('Model history fetch failed ($serverUrl): $e');
      rethrow;
    }
  }

  Future<String> submitWeights({
    required Float32List weights,
    required int baseVersion,
    required int sampleCount,
    required double localLoss,
    required double localAccuracy,
    required double trainTimeMs,
    required String inputMode,
  }) async {
    final baseUrl = modelManager.serverUrl;
    final uri = Uri.parse('$baseUrl/api/v1/model/submit');

    try {
      final request = http.MultipartRequest('POST', uri)
        ..fields['client_id'] = modelManager.clientId
        ..fields['base_version'] = baseVersion.toString()
        ..fields['sample_count'] = sampleCount.toString()
        ..fields['local_loss'] = localLoss.toStringAsFixed(6)
        ..fields['local_accuracy'] = localAccuracy.toStringAsFixed(6)
        ..fields['platform'] = 'android'
        ..fields['input_mode'] = inputMode
        ..fields['train_time_ms'] = trainTimeMs.toStringAsFixed(2)
        ..files.add(
          http.MultipartFile.fromBytes(
            'weights',
            weights.buffer.asUint8List(
              weights.offsetInBytes,
              weights.lengthInBytes,
            ),
            filename: 'weights.bin',
          ),
        );

      final streamed = await _httpClient
          .send(request)
          .timeout(const Duration(seconds: 15));
      final response = await http.Response.fromStream(streamed);

      if (response.statusCode == 200) {
        final body = jsonDecode(response.body) as Map<String, dynamic>;
        final status = body['status']?.toString() ?? 'accepted';
        logger.log(
          'Submitted base_v=$baseVersion ($sampleCount samples, loss=${localLoss.toStringAsFixed(4)}) -> 200 OK ($status)',
        );
        if (status == 'accepted' || status == 'duplicate') {
          modelManager.markSubmitted(baseVersion);
        }
        return status;
      }

      if (response.statusCode == 409) {
        logger.log(
          'Submitted base_v=$baseVersion -> 409 Conflict (stale model). Syncing latest...',
        );
        await checkHealthAndSync();
        return 'stale';
      }

      logger.log(
        'Submission rejected: HTTP ${response.statusCode} - ${response.body}',
      );
      return 'error';
    } catch (e) {
      logger.log('Submission failed ($baseUrl): $e');
      return 'error';
    }
  }
}
