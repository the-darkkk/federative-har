import 'dart:async';
import 'dart:io';
import 'dart:isolate';
import 'dart:typed_data';

import 'package:crypto/crypto.dart';
import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'package:flutter_app/core/native_har_bridge.dart';
import 'package:flutter_app/screens/training_report_actions.dart';
import 'package:flutter_app/services/app_version.dart';
import 'package:flutter_app/services/comm_logger.dart';
import 'package:flutter_app/services/dataset_manager.dart';
import 'package:flutter_app/services/fl_api_client.dart';
import 'package:flutter_app/services/live_replay_buffer.dart';
import 'package:flutter_app/services/model_manager.dart';
import 'package:flutter_app/services/round_status_tracker.dart';
import 'package:flutter_app/services/sensor_service.dart';
import 'package:flutter_app/services/training_report.dart';

enum _TrainingSource { datasetNpz, liveSensor }

class TrainScreen extends StatefulWidget {
  final ModelManager modelManager;
  final DatasetManager datasetManager;
  final SensorService sensorService;
  final FlApiClient apiClient;
  final CommLogger logger;
  final RoundStatusTracker roundTracker;
  final TrainingReportStore reportStore;
  final AppVersion appVersion;

  /// False while another tab is shown; cancels a pending countdown.
  final bool active;

  const TrainScreen({
    super.key,
    required this.modelManager,
    required this.datasetManager,
    required this.sensorService,
    required this.apiClient,
    required this.logger,
    required this.roundTracker,
    required this.reportStore,
    this.appVersion = AppVersion.unknown,
    this.active = true,
  });

  @override
  State<TrainScreen> createState() => _TrainScreenState();
}

class _TrainScreenState extends State<TrainScreen> {
  _TrainingSource _source = _TrainingSource.datasetNpz;
  // Presets: full-shard training vs gentle on-device fine-tuning.
  static const int _datasetEpochs = 5;
  static const double _datasetLr = 0.05;
  static const int _liveEpochs = 2;
  static const double _liveLr = 0.005;
  static const List<double> _lrOptions = [0.001, 0.005, 0.01, 0.02, 0.05];

  int _epochs = _datasetEpochs;
  double _learningRate = _datasetLr;
  int _liveLabelIndex = 2; // Walking default
  bool _isTraining = false;

  static const int _countdownSeconds = 3;
  Timer? _countdownTimer;
  int? _countdown; // 3, 2, 1 while counting down
  bool _wasRecording = false;

  @override
  void initState() {
    super.initState();
    _wasRecording = widget.sensorService.isRecording;
    widget.sensorService.addListener(_onSensorChanged);
  }

  @override
  void didUpdateWidget(TrainScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (!widget.active && oldWidget.active) _cancelCountdown();
  }

  @override
  void dispose() {
    _countdownTimer?.cancel();
    widget.sensorService.removeListener(_onSensorChanged);
    super.dispose();
  }

  /// Heavy haptic once a recording ends (target reached or stopped).
  void _onSensorChanged() {
    final recording = widget.sensorService.isRecording;
    if (_wasRecording && !recording) HapticFeedback.heavyImpact();
    _wasRecording = recording;
  }

  double? _preAcc;
  double? _postAcc;
  double? _finalLoss;
  double? _trainTimeMs;
  String? _submitStatus;

  Future<
    ({
      Float32List flatX,
      Int32List labels,
      String inputMode,
      String datasetName,
      String datasetSha256,
    })
  >
  _prepareTrainingData() async {
    if (_source == _TrainingSource.liveSensor) {
      final buffer = widget.sensorService.replayBuffer;
      if (!buffer.canTrain) {
        throw StateError('Record at least 2 different activities first.');
      }
      final batch = buffer.buildShuffledBatch(
        widget.modelManager.clientId.hashCode ^ widget.modelManager.version,
      );
      // No file behind live windows: hash the float32 features and int32
      // labels in training order instead.
      final digest = sha256.convert([
        ...batch.flatX.buffer.asUint8List(),
        ...batch.labels.buffer.asUint8List(),
      ]);
      return (
        flatX: batch.flatX,
        labels: batch.labels,
        inputMode: 'sensor',
        datasetName: 'live_replay_buffer',
        datasetSha256: digest.toString(),
      );
    }

    final info = widget.datasetManager.selectedDataset;
    final npz = await widget.datasetManager.loadSelectedDataset();
    final fileBytes = await File(info!.path).readAsBytes();
    return (
      flatX: npz.flatX,
      labels: npz.labels,
      inputMode: 'dataset',
      datasetName: info.name,
      datasetSha256: sha256.convert(fileBytes).toString(),
    );
  }

  Widget _buildRoundBanner(ThemeData theme) {
    final status = widget.roundTracker.status;
    final submitted = widget.modelManager.submittedVersion;
    final detail = status != null ? status.summary : 'waiting for round status';
    return Container(
      width: double.infinity,
      padding: const EdgeInsets.symmetric(horizontal: 12, vertical: 10),
      decoration: BoxDecoration(
        color: theme.colorScheme.tertiaryContainer,
        borderRadius: BorderRadius.circular(10),
      ),
      child: Row(
        children: [
          SizedBox(
            width: 16,
            height: 16,
            child: CircularProgressIndicator(
              strokeWidth: 2,
              color: theme.colorScheme.onTertiaryContainer,
            ),
          ),
          const SizedBox(width: 10),
          Expanded(
            child: Text(
              'Submitted for v$submitted • $detail',
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.onTertiaryContainer,
              ),
            ),
          ),
        ],
      ),
    );
  }

  void _setSource(_TrainingSource source) {
    if (source == _source) return;
    _cancelCountdown();
    setState(() {
      _source = source;
      if (source == _TrainingSource.liveSensor) {
        _epochs = _liveEpochs;
        _learningRate = _liveLr;
      } else {
        _epochs = _datasetEpochs;
        _learningRate = _datasetLr;
      }
    });
  }

  void _toggleRecording() {
    final sensor = widget.sensorService;
    if (sensor.isRecording) {
      sensor.stopRecording();
    } else if (_countdown != null) {
      _cancelCountdown();
    } else {
      _startCountdown();
    }
  }

  /// 3-2-1 countdown so the tap / pocketing motion is not recorded.
  void _startCountdown() {
    _countdownTimer?.cancel();
    setState(() => _countdown = _countdownSeconds);
    HapticFeedback.selectionClick();
    _countdownTimer = Timer.periodic(const Duration(seconds: 1), (timer) {
      if (!mounted) {
        timer.cancel();
        return;
      }
      final next = (_countdown ?? 1) - 1;
      if (next > 0) {
        setState(() => _countdown = next);
        HapticFeedback.selectionClick();
        return;
      }
      timer.cancel();
      _countdownTimer = null;
      setState(() => _countdown = null);
      widget.sensorService.startRecording(_liveLabelIndex);
      HapticFeedback.mediumImpact();
    });
  }

  void _cancelCountdown() {
    _countdownTimer?.cancel();
    _countdownTimer = null;
    if (_countdown != null && mounted) setState(() => _countdown = null);
  }

  Widget _buildCountdown(ThemeData theme) {
    final scheme = theme.colorScheme;
    return Container(
      padding: const EdgeInsets.fromLTRB(12, 8, 4, 8),
      decoration: BoxDecoration(
        color: scheme.secondaryContainer,
        borderRadius: BorderRadius.circular(12),
      ),
      child: Row(
        children: [
          CircleAvatar(
            radius: 20,
            backgroundColor: scheme.primary,
            foregroundColor: scheme.onPrimary,
            child: Text(
              '$_countdown',
              style: theme.textTheme.titleLarge?.copyWith(
                color: scheme.onPrimary,
                fontWeight: FontWeight.w700,
              ),
            ),
          ),
          const SizedBox(width: 12),
          Expanded(
            child: Text(
              'Get ready: recording '
              '${HarConstants.classNames[_liveLabelIndex]} starts in '
              '$_countdown s',
              style: theme.textTheme.bodyMedium?.copyWith(
                color: scheme.onSecondaryContainer,
              ),
            ),
          ),
          TextButton(onPressed: _cancelCountdown, child: const Text('Cancel')),
        ],
      ),
    );
  }

  List<Widget> _buildLiveSection(ThemeData theme, LiveReplayBuffer replay) {
    final sensor = widget.sensorService;
    final recording = sensor.isRecording;
    final target = recording
        ? sensor.recordingTarget
        : SensorService.defaultRecordingTarget;
    final activity = recording ? sensor.recordingLabel : _liveLabelIndex;
    return [
      Text(
        'Record labeled 50 Hz windows for several activities. Training uses '
        'all recorded classes together (up to ${LiveReplayBuffer.maxPerClass} '
        'windows each).',
        style: theme.textTheme.bodySmall?.copyWith(
          color: theme.colorScheme.onSurfaceVariant,
        ),
      ),
      const SizedBox(height: 12),
      DropdownButtonFormField<int>(
        key: ValueKey(activity),
        initialValue: activity,
        isExpanded: true,
        decoration: const InputDecoration(
          labelText: 'Activity',
          border: OutlineInputBorder(),
          isDense: true,
        ),
        items: List.generate(
          HarConstants.outDim,
          (i) => DropdownMenuItem(
            value: i,
            child: Text(HarConstants.classNames[i]),
          ),
        ),
        onChanged: _isTraining || recording || _countdown != null
            ? null
            : (val) {
                if (val != null) setState(() => _liveLabelIndex = val);
              },
      ),
      const SizedBox(height: 10),
      if (_countdown != null)
        _buildCountdown(theme)
      else
        SizedBox(
          width: double.infinity,
          child: FilledButton.tonalIcon(
            onPressed: _isTraining ? null : _toggleRecording,
            icon: Icon(recording ? Icons.stop : Icons.fiber_manual_record),
            label: Text(
              recording
                  ? 'Stop Recording (${sensor.recordedInSession} / $target)'
                  : 'Record $target Windows',
            ),
          ),
        ),
      if (recording) ...[
        const SizedBox(height: 8),
        ClipRRect(
          borderRadius: BorderRadius.circular(4),
          child: LinearProgressIndicator(
            value: sensor.recordedInSession / target,
            minHeight: 6,
          ),
        ),
      ],
      const SizedBox(height: 12),
      Row(
        children: [
          Expanded(
            child: Text(
              'Replay buffer: ${replay.totalWindows} windows, '
              '${replay.populatedClassCount} classes',
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.bodyMedium?.copyWith(
                fontWeight: FontWeight.w600,
              ),
            ),
          ),
          TextButton.icon(
            onPressed: _isTraining || recording || replay.totalWindows == 0
                ? null
                : replay.clearAll,
            icon: const Icon(Icons.delete_sweep_outlined, size: 18),
            label: const Text('Clear Buffer'),
          ),
        ],
      ),
      const SizedBox(height: 6),
      Wrap(
        spacing: 6,
        runSpacing: 6,
        children: List.generate(HarConstants.outDim, (i) {
          final count = replay.countForClass(i);
          final populated = count > 0;
          return Chip(
            visualDensity: VisualDensity.compact,
            materialTapTargetSize: MaterialTapTargetSize.shrinkWrap,
            backgroundColor: populated
                ? theme.colorScheme.primaryContainer
                : null,
            side: populated ? BorderSide.none : null,
            label: Text(
              '${HarConstants.classNames[i]}: $count',
              style: theme.textTheme.labelSmall?.copyWith(
                color: populated
                    ? theme.colorScheme.onPrimaryContainer
                    : theme.colorScheme.onSurfaceVariant,
                fontWeight: populated ? FontWeight.w600 : FontWeight.normal,
              ),
            ),
          );
        }),
      ),
    ];
  }

  List<Widget> _buildHyperparameters(ThemeData theme) {
    final labelStyle = theme.textTheme.bodyMedium?.copyWith(
      fontWeight: FontWeight.w600,
    );
    return [
      Row(
        children: [
          SizedBox(
            width: 88,
            child: Text('Epochs: $_epochs', style: labelStyle),
          ),
          Expanded(
            child: Slider(
              value: _epochs.toDouble(),
              min: 1,
              max: 15,
              divisions: 14,
              label: '$_epochs',
              onChanged: _isTraining
                  ? null
                  : (v) => setState(() => _epochs = v.round()),
            ),
          ),
        ],
      ),
      const SizedBox(height: 4),
      Text('Learning Rate', style: labelStyle),
      const SizedBox(height: 6),
      Wrap(
        spacing: 6,
        runSpacing: 6,
        children: _lrOptions
            .map(
              (lr) => ChoiceChip(
                label: Text('$lr'),
                selected: _learningRate == lr,
                visualDensity: VisualDensity.compact,
                onSelected: _isTraining
                    ? null
                    : (_) => setState(() => _learningRate = lr),
              ),
            )
            .toList(),
      ),
      const SizedBox(height: 8),
    ];
  }

  Future<void> _importNpz() async {
    final count = await widget.datasetManager.importNpzFiles();
    if (!mounted) return;
    if (count > 0) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(content: Text('Imported $count .npz dataset(s)')),
      );
    }
  }

  Future<void> _trainAndSubmit() async {
    final baseWeights = widget.modelManager.weights;
    if (baseWeights == null || _isTraining) return;

    setState(() {
      _isTraining = true;
      _submitStatus = null;
    });

    try {
      final baseVersion = widget.modelManager.version;
      final prepared = await _prepareTrainingData();
      final sampleCount = prepared.labels.length;
      final epochs = _epochs;
      final learningRate = _learningRate;
      final seed =
          (widget.modelManager.clientId.hashCode ^ baseVersion) & 0xFFFFFFFF;
      final initialWeights = Float32List.fromList(baseWeights);

      final params = TrainTaskParams(
        initialWeights: initialWeights,
        flatX: prepared.flatX,
        labels: prepared.labels,
        numSamples: sampleCount,
        inDim: HarConstants.inDim,
        hidDim: HarConstants.hidDim,
        outDim: HarConstants.outDim,
        epochs: epochs,
        batchSize: 32,
        learningRate: learningRate,
        seed: seed,
        collectDiagnostics: true,
      );

      widget.logger.log(
        'Starting on-device training: $sampleCount windows (${prepared.inputMode}), $epochs epochs, lr=$learningRate',
      );

      final result = await _runTrainingInBackground(params);

      widget.logger.log(
        'Trained $epochs epochs in ${result.trainTimeMs.toStringAsFixed(1)}ms '
        '(pre_acc=${(result.preAcc * 100).toStringAsFixed(1)}%, '
        'post_acc=${(result.postAcc * 100).toStringAsFixed(1)}%, '
        'loss=${result.finalLoss.toStringAsFixed(4)})',
      );

      await widget.reportStore.record(
        buildTrainingReport(
          timestampUtc: DateTime.now().toUtc(),
          appVersion: widget.appVersion.label,
          baseModelVersion: baseVersion,
          inputMode: prepared.inputMode == 'sensor' ? 'live_sensor' : 'dataset',
          datasetName: prepared.datasetName,
          datasetSha256: prepared.datasetSha256,
          numSamples: sampleCount,
          batchSize: params.batchSize,
          epochs: epochs,
          learningRate: learningRate,
          shuffleSeed: seed,
          initialWeights: initialWeights,
          result: result,
        ),
      );

      final status = await widget.apiClient.submitWeights(
        weights: result.updatedWeights,
        baseVersion: baseVersion,
        sampleCount: sampleCount,
        localLoss: result.finalLoss,
        localAccuracy: result.postAcc,
        trainTimeMs: result.trainTimeMs,
        inputMode: prepared.inputMode,
      );

      if (!mounted) return;
      setState(() {
        _preAcc = result.preAcc;
        _postAcc = result.postAcc;
        _finalLoss = result.finalLoss;
        _trainTimeMs = result.trainTimeMs;
        _submitStatus = status;
      });
    } catch (e) {
      widget.logger.log('Training error: $e');
      if (mounted) {
        ScaffoldMessenger.of(context)
            .showSnackBar(SnackBar(content: Text('Training failed: $e')));
      }
    } finally {
      if (mounted) {
        setState(() => _isTraining = false);
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return ListenableBuilder(
      listenable: Listenable.merge([
        widget.modelManager,
        widget.datasetManager,
        widget.sensorService,
        widget.sensorService.replayBuffer,
        widget.roundTracker,
      ]),
      builder: (context, _) {
        final datasets = widget.datasetManager.availableDatasets;
        final selected = widget.datasetManager.selectedDataset;
        final replay = widget.sensorService.replayBuffer;

        final awaitingRound = widget.modelManager.isAwaitingRound;
        final canTrain =
            !_isTraining &&
            !awaitingRound &&
            !widget.sensorService.isRecording &&
            _countdown == null &&
            widget.modelManager.weights != null &&
            ((_source == _TrainingSource.datasetNpz && selected != null) ||
                (_source == _TrainingSource.liveSensor && replay.canTrain));

        return ListView(
          padding: const EdgeInsets.all(16),
          children: [
            Card(
              elevation: 0,
              color: theme.colorScheme.surfaceContainerHighest.withAlpha(110),
              child: Padding(
                padding: const EdgeInsets.all(16),
                child: Column(
                  crossAxisAlignment: CrossAxisAlignment.start,
                  children: [
                    Text(
                      'On-Device Training Source',
                      style: theme.textTheme.titleMedium,
                    ),
                    const SizedBox(height: 12),
                    SizedBox(
                      width: double.infinity,
                      child: SegmentedButton<_TrainingSource>(
                        segments: const [
                          ButtonSegment(
                            value: _TrainingSource.datasetNpz,
                            label: Text('Dataset (.npz)'),
                            icon: Icon(Icons.folder_zip_outlined),
                          ),
                          ButtonSegment(
                            value: _TrainingSource.liveSensor,
                            label: Text('Live Sensor'),
                            icon: Icon(Icons.sensors),
                          ),
                        ],
                        selected: {_source},
                        onSelectionChanged: _isTraining
                            ? null
                            : (selection) => _setSource(selection.first),
                      ),
                    ),
                    const SizedBox(height: 14),
                    if (_source == _TrainingSource.datasetNpz) ...[
                      if (datasets.isEmpty)
                        Container(
                          width: double.infinity,
                          padding: const EdgeInsets.all(12),
                          decoration: BoxDecoration(
                            color: theme.colorScheme.surface,
                            borderRadius: BorderRadius.circular(10),
                            border: Border.all(
                              color: theme.colorScheme.outlineVariant,
                            ),
                          ),
                          child: Column(
                            crossAxisAlignment: CrossAxisAlignment.start,
                            children: [
                              Text(
                                'No .npz files found. Transfer client_*.npz files from data/processed/ to your phone and tap Import .npz.',
                                style: theme.textTheme.bodySmall,
                              ),
                              const SizedBox(height: 10),
                              OutlinedButton.icon(
                                onPressed: _isTraining ? null : _importNpz,
                                icon: const Icon(Icons.file_upload_outlined),
                                label: const Text('Import .npz'),
                              ),
                            ],
                          ),
                        )
                      else ...[
                        DropdownButtonFormField<String>(
                          initialValue: selected?.name,
                          isExpanded: true,
                          decoration: const InputDecoration(
                            labelText: 'Selected Dataset',
                            border: OutlineInputBorder(),
                            isDense: true,
                          ),
                          items: datasets
                              .map(
                                (d) => DropdownMenuItem(
                                  value: d.name,
                                  child: Text(
                                    d.displayLabel,
                                    overflow: TextOverflow.ellipsis,
                                  ),
                                ),
                              )
                              .toList(),
                          onChanged: _isTraining
                              ? null
                              : (val) =>
                                    widget.datasetManager.selectDataset(val),
                        ),
                        const SizedBox(height: 10),
                        Row(
                          children: [
                            OutlinedButton.icon(
                              onPressed: _isTraining ? null : _importNpz,
                              icon: const Icon(
                                Icons.file_upload_outlined,
                                size: 18,
                              ),
                              label: const Text('Import .npz'),
                            ),
                            const Spacer(),
                            if (selected != null)
                              TextButton.icon(
                                onPressed: _isTraining
                                    ? null
                                    : () => widget.datasetManager.deleteDataset(
                                        selected.name,
                                      ),
                                icon: const Icon(
                                  Icons.delete_outline,
                                  size: 18,
                                ),
                                label: const Text('Remove'),
                              ),
                          ],
                        ),
                      ],
                    ] else
                      ..._buildLiveSection(theme, replay),
                    const SizedBox(height: 16),
                    ..._buildHyperparameters(theme),
                    if (_source == _TrainingSource.liveSensor &&
                        !replay.canTrain) ...[
                      const SizedBox(height: 4),
                      Row(
                        children: [
                          Icon(
                            Icons.info_outline,
                            size: 16,
                            color: theme.colorScheme.error,
                          ),
                          const SizedBox(width: 6),
                          Expanded(
                            child: Text(
                              'Record at least 2 different activities to prevent catastrophic forgetting.',
                              style: theme.textTheme.bodySmall?.copyWith(
                                color: theme.colorScheme.error,
                              ),
                            ),
                          ),
                        ],
                      ),
                    ],
                    if (awaitingRound) ...[
                      const SizedBox(height: 4),
                      _buildRoundBanner(theme),
                    ],
                    const SizedBox(height: 8),
                    SizedBox(
                      width: double.infinity,
                      child: FilledButton.icon(
                        onPressed: canTrain ? _trainAndSubmit : null,
                        icon: _isTraining
                            ? const SizedBox(
                                width: 18,
                                height: 18,
                                child: CircularProgressIndicator(
                                  strokeWidth: 2,
                                ),
                              )
                            : const Icon(Icons.model_training),
                        label: Text(
                          _isTraining
                              ? 'Training in C99 Isolate...'
                              : 'Train & Submit Weights',
                        ),
                      ),
                    ),
                  ],
                ),
              ),
            ),
            if (_finalLoss != null) ...[
              const SizedBox(height: 12),
              Card(
                elevation: 0,
                color: theme.colorScheme.secondaryContainer.withAlpha(110),
                child: Padding(
                  padding: const EdgeInsets.all(16),
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Row(
                        children: [
                          Text(
                            'Last Training Run',
                            style: theme.textTheme.titleMedium,
                          ),
                          const Spacer(),
                          if (_submitStatus != null)
                            Chip(
                              label: Text(_submitStatus!.toUpperCase()),
                              visualDensity: VisualDensity.compact,
                            ),
                        ],
                      ),
                      const SizedBox(height: 12),
                      Row(
                        children: [
                          _MetricBox(
                            label: 'Pre-train Acc',
                            value: '${(_preAcc! * 100).toStringAsFixed(1)}%',
                          ),
                          _MetricBox(
                            label: 'Post-train Acc',
                            value: '${(_postAcc! * 100).toStringAsFixed(1)}%',
                          ),
                          _MetricBox(
                            label: 'Loss',
                            value: _finalLoss!.toStringAsFixed(4),
                          ),
                          _MetricBox(
                            label: 'Train Time',
                            value: '${_trainTimeMs!.toStringAsFixed(1)} ms',
                          ),
                        ],
                      ),
                      const SizedBox(height: 8),
                      TrainingReportActions(store: widget.reportStore),
                    ],
                  ),
                ),
              ),
            ],
          ],
        );
      },
    );
  }
}

Future<TrainTaskResult> _runTrainingInBackground(TrainTaskParams params) {
  return Isolate.run(() => runTrainingIsolate(params));
}

class _MetricBox extends StatelessWidget {
  final String label;
  final String value;

  const _MetricBox({required this.label, required this.value});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Expanded(
      child: Column(
        children: [
          Text(
            label,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
            textAlign: TextAlign.center,
          ),
          const SizedBox(height: 4),
          Text(
            value,
            style: theme.textTheme.titleSmall?.copyWith(
              fontWeight: FontWeight.bold,
              fontFeatures: const [FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }
}
