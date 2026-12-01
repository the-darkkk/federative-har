import 'dart:async';

import 'package:flutter/foundation.dart';

import 'package:flutter_app/services/comm_logger.dart';
import 'package:flutter_app/services/fl_api_client.dart';
import 'package:flutter_app/services/model_manager.dart';

/// Polls `GET /api/v1/round/status` while this client's submission for the
/// current model version is pending, and syncs the new global model as soon
/// as the server has aggregated the round.
class RoundStatusTracker extends ChangeNotifier {
  static const Duration pollInterval = Duration(seconds: 2);

  final FlApiClient apiClient;
  final ModelManager modelManager;
  final CommLogger logger;

  RoundStatus? _status;
  DateTime? _updatedAt;
  Timer? _timer;
  bool _fetching = false;
  bool _syncing = false;
  bool _disposed = false;

  RoundStatusTracker({
    required this.apiClient,
    required this.modelManager,
    required this.logger,
  }) {
    modelManager.addListener(_onModelChanged);
    _onModelChanged();
  }

  RoundStatus? get status => _status;
  DateTime? get updatedAt => _updatedAt;
  bool get isPolling => _timer != null;

  void _onModelChanged() {
    if (modelManager.isAwaitingRound) {
      if (_timer == null) {
        _timer = Timer.periodic(pollInterval, (_) => refresh());
        refresh();
      }
    } else if (_timer != null) {
      _timer!.cancel();
      _timer = null;
      refresh(); // show the freshly started round once
    }
  }

  /// Fetches the round status once; while awaiting, also detects completion.
  Future<void> refresh() async {
    if (_fetching || _disposed) return;
    _fetching = true;
    try {
      final status = await apiClient.fetchRoundStatus(modelManager.serverUrl);
      if (_disposed || status == null) return;
      _status = status;
      _updatedAt = DateTime.now();
      notifyListeners();
      if (modelManager.isAwaitingRound) await _checkRoundProgress(status);
    } finally {
      _fetching = false;
    }
  }

  Future<void> _checkRoundProgress(RoundStatus status) async {
    final current = modelManager.currentVersion;
    if (status.targetVersion > current + 1) {
      // Server aggregated past our base version: pull the new model.
      if (_syncing) return;
      _syncing = true;
      try {
        logger.log(
          'Round complete (server training v${status.targetVersion}), syncing',
        );
        await apiClient.checkHealthAndSync();
      } finally {
        _syncing = false;
      }
    } else if (status.targetVersion <= current || status.acceptedClients == 0) {
      // Our pending update is no longer held by the server (e.g. restart).
      logger.log('Submission for v$current is no longer pending, unlocking');
      modelManager.clearSubmitted();
    }
  }

  @override
  void dispose() {
    _disposed = true;
    _timer?.cancel();
    _timer = null;
    modelManager.removeListener(_onModelChanged);
    super.dispose();
  }
}
