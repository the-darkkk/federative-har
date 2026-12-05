import 'package:material_ui/material_ui.dart';

import 'package:flutter_app/core/native_har_bridge.dart';
import 'package:flutter_app/services/comm_logger.dart';
import 'package:flutter_app/services/dataset_manager.dart';
import 'package:flutter_app/services/dataset_playback.dart';
import 'package:flutter_app/services/fl_api_client.dart';
import 'package:flutter_app/services/model_manager.dart';
import 'package:flutter_app/services/sensor_service.dart';

enum MonitorSource { live, dataset }

class MonitorScreen extends StatefulWidget {
  final ModelManager modelManager;
  final SensorService sensorService;
  final DatasetManager datasetManager;
  final FlApiClient apiClient;
  final CommLogger logger;

  const MonitorScreen({
    super.key,
    required this.modelManager,
    required this.sensorService,
    required this.datasetManager,
    required this.apiClient,
    required this.logger,
  });

  @override
  State<MonitorScreen> createState() => _MonitorScreenState();
}

class _MonitorScreenState extends State<MonitorScreen> {
  bool _isSyncing = false;
  bool _isImporting = false;
  MonitorSource _source = MonitorSource.live;
  late final DatasetPlayback _playback;

  @override
  void initState() {
    super.initState();
    _playback = DatasetPlayback(
      bridge: widget.sensorService.bridge,
      modelManager: widget.modelManager,
      datasetManager: widget.datasetManager,
      logger: widget.logger,
    );
  }

  @override
  void dispose() {
    _playback.dispose();
    super.dispose();
  }

  void _setSource(MonitorSource source) {
    setState(() => _source = source);
    _playback.active = source == MonitorSource.dataset;
  }

  Future<void> _handleQuickSync() async {
    if (_isSyncing) return;
    setState(() => _isSyncing = true);
    final ok = await widget.apiClient.checkHealthAndSync();
    if (!mounted) return;
    setState(() => _isSyncing = false);
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          ok
              ? 'Synced: ${widget.modelManager.displayLabel}'
              : 'Sync failed — check Settings tab',
        ),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  Future<void> _importNpz() async {
    if (_isImporting) return;
    setState(() => _isImporting = true);
    final count = await widget.datasetManager.importNpzFiles();
    if (!mounted) return;
    setState(() => _isImporting = false);
    if (count > 0) {
      await _playback.select(widget.datasetManager.selectedDatasetName);
    }
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      SnackBar(
        content: Text(
          count > 0 ? 'Imported $count .npz file(s)' : 'No .npz files imported',
        ),
        duration: const Duration(seconds: 2),
      ),
    );
  }

  static IconData _iconForClass(int idx) {
    switch (idx) {
      case 0:
        return Icons.south_east; // Downstairs
      case 1:
        return Icons.north_east; // Upstairs
      case 2:
        return Icons.directions_walk; // Walking
      case 3:
        return Icons.directions_run; // Jogging
      case 4:
        return Icons.airline_seat_recline_normal; // Sitting
      case 5:
        return Icons.accessibility_new; // Standing
      default:
        return Icons.sensors;
    }
  }

  static String _className(int idx, {String fallback = '--'}) =>
      (idx >= 0 && idx < HarConstants.classNames.length)
          ? HarConstants.classNames[idx]
          : fallback;

  @override
  Widget build(BuildContext context) {
    final isLive = _source == MonitorSource.live;
    return ListenableBuilder(
      listenable: Listenable.merge([
        widget.modelManager,
        if (isLive) widget.sensorService else ...[
          _playback,
          widget.datasetManager,
        ],
      ]),
      builder: (context, _) {
        final theme = Theme.of(context);
        return ListView(
          padding: const EdgeInsets.all(16),
          children: [
            _buildHeader(),
            const SizedBox(height: 12),
            SizedBox(
              width: double.infinity,
              child: SegmentedButton<MonitorSource>(
                segments: const [
                  ButtonSegment(
                    value: MonitorSource.live,
                    icon: Icon(Icons.sensors),
                    label: Text('Live Sensor'),
                  ),
                  ButtonSegment(
                    value: MonitorSource.dataset,
                    icon: Icon(Icons.dataset_outlined),
                    label: Text('Dataset (.npz)'),
                  ),
                ],
                selected: {_source},
                showSelectedIcon: false,
                onSelectionChanged: (s) => _setSource(s.first),
              ),
            ),
            const SizedBox(height: 12),
            if (isLive) ...[
              _buildPredictionCard(
                theme,
                predIdx: widget.sensorService.predictedIndex,
                label: widget.sensorService.predictedLabel,
                confidence: widget.sensorService.confidence,
                probabilities: widget.sensorService.probabilities,
              ),
              const SizedBox(height: 12),
              _buildTelemetryCard(theme),
            ] else ...[
              _buildPlaybackCard(theme),
              if (_playback.hasDataset) ...[
                const SizedBox(height: 12),
                _buildPredictionCard(
                  theme,
                  predIdx: _playback.predictedIndex,
                  label: _className(
                    _playback.predictedIndex,
                    fallback: 'No model',
                  ),
                  confidence: _playback.confidence,
                  probabilities: _playback.probabilities,
                  footer: _buildGroundTruthRow(theme),
                ),
              ],
            ],
          ],
        );
      },
    );
  }

  Widget _buildHeader() {
    final model = widget.modelManager;
    return Row(
      children: [
        Expanded(
          child: Align(
            alignment: Alignment.centerLeft,
            child: ActionChip(
              avatar: Icon(
                model.source == 'server' ? Icons.cloud_done : Icons.memory,
                size: 18,
              ),
              label: Text(model.displayLabel, overflow: TextOverflow.ellipsis),
              onPressed: _handleQuickSync,
            ),
          ),
        ),
        const SizedBox(width: 8),
        IconButton.filledTonal(
          onPressed: _isSyncing ? null : _handleQuickSync,
          tooltip: 'Sync with server',
          icon: _isSyncing
              ? const SizedBox(
                  width: 18,
                  height: 18,
                  child: CircularProgressIndicator(strokeWidth: 2),
                )
              : const Icon(Icons.sync),
        ),
      ],
    );
  }

  Widget _buildPredictionCard(
    ThemeData theme, {
    required int predIdx,
    required String label,
    required double confidence,
    required List<double> probabilities,
    Widget? footer,
  }) {
    final confPct = (confidence * 100).toStringAsFixed(1);
    return Card(
      elevation: 0,
      color: theme.colorScheme.primaryContainer.withAlpha(90),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                CircleAvatar(
                  radius: 26,
                  backgroundColor: theme.colorScheme.primary,
                  foregroundColor: theme.colorScheme.onPrimary,
                  child: Icon(_iconForClass(predIdx), size: 28),
                ),
                const SizedBox(width: 14),
                Expanded(
                  child: Column(
                    crossAxisAlignment: CrossAxisAlignment.start,
                    children: [
                      Text(
                        'Predicted Activity',
                        style: theme.textTheme.labelMedium?.copyWith(
                          color: theme.colorScheme.onSurfaceVariant,
                        ),
                      ),
                      Text(
                        label,
                        overflow: TextOverflow.ellipsis,
                        style: theme.textTheme.headlineSmall?.copyWith(
                          fontWeight: FontWeight.bold,
                        ),
                      ),
                    ],
                  ),
                ),
                Text(
                  predIdx >= 0 ? '$confPct%' : '--',
                  style: theme.textTheme.titleLarge?.copyWith(
                    fontWeight: FontWeight.w700,
                    color: theme.colorScheme.primary,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            ClipRRect(
              borderRadius: BorderRadius.circular(6),
              child: LinearProgressIndicator(
                value: predIdx >= 0 ? confidence : 0.0,
                minHeight: 8,
              ),
            ),
            if (footer != null) ...[
              const SizedBox(height: 12),
              footer,
            ],
            const SizedBox(height: 16),
            Text('Class Probabilities', style: theme.textTheme.labelLarge),
            const SizedBox(height: 8),
            ...List.generate(HarConstants.outDim, (i) {
              final p = probabilities[i];
              final isTop = i == predIdx;
              return Padding(
                padding: const EdgeInsets.symmetric(vertical: 3),
                child: Row(
                  children: [
                    SizedBox(
                      width: 88,
                      child: Text(
                        HarConstants.classNames[i],
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontWeight:
                              isTop ? FontWeight.bold : FontWeight.normal,
                        ),
                      ),
                    ),
                    Expanded(
                      child: ClipRRect(
                        borderRadius: BorderRadius.circular(4),
                        child: LinearProgressIndicator(
                          value: p.clamp(0.0, 1.0),
                          minHeight: 6,
                          color: isTop
                              ? theme.colorScheme.primary
                              : theme.colorScheme.secondary,
                        ),
                      ),
                    ),
                    const SizedBox(width: 8),
                    SizedBox(
                      width: 44,
                      child: Text(
                        '${(p * 100).toStringAsFixed(1)}%',
                        textAlign: TextAlign.end,
                        style: theme.textTheme.bodySmall?.copyWith(
                          fontFeatures: const [FontFeature.tabularFigures()],
                        ),
                      ),
                    ),
                  ],
                ),
              );
            }),
          ],
        ),
      ),
    );
  }

  Widget _buildGroundTruthRow(ThemeData theme) {
    final hasPrediction = _playback.predictedIndex >= 0;
    final match = _playback.isMatch;
    final scheme = theme.colorScheme;
    final badgeBg = !hasPrediction
        ? scheme.surfaceContainerHighest
        : match
            ? scheme.tertiaryContainer
            : scheme.errorContainer;
    final badgeFg = !hasPrediction
        ? scheme.onSurfaceVariant
        : match
            ? scheme.onTertiaryContainer
            : scheme.onErrorContainer;

    return Row(
      children: [
        Icon(Icons.flag_outlined, size: 18, color: scheme.onSurfaceVariant),
        const SizedBox(width: 8),
        Expanded(
          child: Column(
            crossAxisAlignment: CrossAxisAlignment.start,
            children: [
              Text(
                'Ground Truth',
                style: theme.textTheme.labelMedium?.copyWith(
                  color: scheme.onSurfaceVariant,
                ),
              ),
              Text(
                _className(_playback.groundTruthIndex, fallback: 'Unknown'),
                overflow: TextOverflow.ellipsis,
                style: theme.textTheme.titleMedium?.copyWith(
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
        ),
        const SizedBox(width: 8),
        Container(
          padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 6),
          decoration: BoxDecoration(
            color: badgeBg,
            borderRadius: BorderRadius.circular(16),
          ),
          child: Row(
            mainAxisSize: MainAxisSize.min,
            children: [
              Icon(
                !hasPrediction
                    ? Icons.help_outline
                    : match
                        ? Icons.check_circle
                        : Icons.cancel,
                size: 16,
                color: badgeFg,
              ),
              const SizedBox(width: 4),
              Text(
                !hasPrediction ? 'N/A' : (match ? 'Match' : 'Mismatch'),
                style: theme.textTheme.labelMedium?.copyWith(
                  color: badgeFg,
                  fontWeight: FontWeight.w600,
                ),
              ),
            ],
          ),
        ),
      ],
    );
  }

  Widget _buildPlaybackCard(ThemeData theme) {
    final datasets = widget.datasetManager.availableDatasets;
    final pb = _playback;

    final Widget body;
    if (datasets.isEmpty) {
      body = Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            'No .npz datasets imported yet. Import a shard with X [N, 31] '
            'float32 and y [N] labels.',
            style: theme.textTheme.bodySmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: 10),
          FilledButton.tonalIcon(
            onPressed: _isImporting ? null : _importNpz,
            icon: const Icon(Icons.file_upload_outlined, size: 18),
            label: const Text('Import .npz'),
          ),
        ],
      );
    } else {
      final total = pb.length;
      body = Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Row(
            children: [
              Expanded(
                child: DropdownButtonFormField<String>(
                  key: ValueKey(pb.datasetName),
                  initialValue: pb.datasetName,
                  isExpanded: true,
                  decoration: const InputDecoration(
                    labelText: 'Dataset',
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
                  onChanged: (val) => pb.select(val),
                ),
              ),
              const SizedBox(width: 4),
              IconButton(
                onPressed: _isImporting ? null : _importNpz,
                tooltip: 'Import .npz',
                icon: const Icon(Icons.file_upload_outlined),
              ),
            ],
          ),
          if (pb.isLoading) ...[
            const SizedBox(height: 12),
            const LinearProgressIndicator(),
          ],
          if (pb.error != null) ...[
            const SizedBox(height: 8),
            Text(
              'Load error: ${pb.error}',
              style: theme.textTheme.bodySmall?.copyWith(
                color: theme.colorScheme.error,
              ),
            ),
          ],
          if (pb.hasDataset) ...[
            const SizedBox(height: 8),
            Row(
              children: [
                Expanded(
                  child: Slider(
                    value: pb.index.toDouble(),
                    min: 0,
                    max: total > 1 ? (total - 1).toDouble() : 1,
                    divisions: total > 1 ? total - 1 : null,
                    label: '${pb.index + 1}',
                    onChanged: total > 1 ? (v) => pb.seek(v.round()) : null,
                  ),
                ),
                Text(
                  '${pb.index + 1} / $total',
                  style: theme.textTheme.labelLarge?.copyWith(
                    fontFeatures: const [FontFeature.tabularFigures()],
                  ),
                ),
              ],
            ),
            Row(
              mainAxisAlignment: MainAxisAlignment.center,
              children: [
                IconButton(
                  onPressed: pb.index > 0 ? pb.previous : null,
                  tooltip: 'Previous window',
                  icon: const Icon(Icons.skip_previous),
                ),
                const SizedBox(width: 12),
                IconButton.filled(
                  onPressed: pb.togglePlay,
                  tooltip: pb.isPlaying ? 'Pause' : 'Play (1.5 s per window)',
                  icon: Icon(pb.isPlaying ? Icons.pause : Icons.play_arrow),
                ),
                const SizedBox(width: 12),
                IconButton(
                  onPressed: pb.index < total - 1 ? pb.next : null,
                  tooltip: 'Next window',
                  icon: const Icon(Icons.skip_next),
                ),
              ],
            ),
          ],
        ],
      );
    }

    return Card(
      elevation: 0,
      color: theme.colorScheme.surfaceContainerHighest.withAlpha(120),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            Row(
              children: [
                const Icon(Icons.dataset_outlined, size: 20),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    'Dataset Playback',
                    style: theme.textTheme.titleMedium,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 12),
            body,
          ],
        ),
      ),
    );
  }

  Widget _buildTelemetryCard(ThemeData theme) {
    final sensor = widget.sensorService;
    return Card(
      elevation: 0,
      color: theme.colorScheme.surfaceContainerHighest.withAlpha(120),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                const Icon(Icons.speed, size: 20),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    'Live IMU Telemetry',
                    style: theme.textTheme.titleMedium,
                    overflow: TextOverflow.ellipsis,
                  ),
                ),
                const SizedBox(width: 8),
                Container(
                  padding: const EdgeInsets.symmetric(
                    horizontal: 8,
                    vertical: 4,
                  ),
                  decoration: BoxDecoration(
                    color: theme.colorScheme.secondaryContainer,
                    borderRadius: BorderRadius.circular(12),
                  ),
                  child: Text(
                    'Buffer ${sensor.bufferFill}/${SensorService.windowSize}',
                    style: theme.textTheme.labelSmall,
                  ),
                ),
              ],
            ),
            if (sensor.sensorError != null) ...[
              const SizedBox(height: 8),
              Text(
                'Sensor error: ${sensor.sensorError}',
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.error,
                ),
              ),
            ],
            if (sensor.gyroError != null) ...[
              const SizedBox(height: 8),
              Text(
                'Gyroscope unavailable, rotation features are 0: '
                '${sensor.gyroError}',
                style: theme.textTheme.bodySmall?.copyWith(
                  color: theme.colorScheme.error,
                ),
              ),
            ],
            const SizedBox(height: 12),
            Text(
              'Accelerometer (m/s²) · ${_rate(sensor.accelRateHz)}',
              style: theme.textTheme.labelMedium,
            ),
            const SizedBox(height: 4),
            Row(
              children: [
                _TelemetryTile(label: 'X', value: sensor.x.toStringAsFixed(2)),
                _TelemetryTile(label: 'Y', value: sensor.y.toStringAsFixed(2)),
                _TelemetryTile(label: 'Z', value: sensor.z.toStringAsFixed(2)),
                _TelemetryTile(
                  label: '|a| (g)',
                  value: sensor.magnitudeG.toStringAsFixed(3),
                  highlight: true,
                ),
              ],
            ),
            const SizedBox(height: 8),
            Text(
              'Gyroscope (rad/s) · ${_rate(sensor.gyroRateHz)}',
              style: theme.textTheme.labelMedium,
            ),
            const SizedBox(height: 4),
            Row(
              children: [
                _TelemetryTile(label: 'X', value: sensor.gx.toStringAsFixed(2)),
                _TelemetryTile(label: 'Y', value: sensor.gy.toStringAsFixed(2)),
                _TelemetryTile(label: 'Z', value: sensor.gz.toStringAsFixed(2)),
                _TelemetryTile(
                  label: '|w|',
                  value: sensor.gyroMagnitude.toStringAsFixed(3),
                  highlight: true,
                ),
              ],
            ),
            const SizedBox(height: 8),
            const Divider(height: 1),
            const SizedBox(height: 4),
            Row(
              children: [
                Icon(
                  Icons.directions_walk,
                  size: 20,
                  color: theme.colorScheme.primary,
                ),
                const SizedBox(width: 8),
                Text('Steps', style: theme.textTheme.titleSmall),
                const SizedBox(width: 12),
                Expanded(
                  child: Text(
                    '${sensor.stepCount}',
                    overflow: TextOverflow.ellipsis,
                    style: theme.textTheme.titleLarge?.copyWith(
                      fontWeight: FontWeight.w700,
                      color: theme.colorScheme.primary,
                      fontFeatures: const [FontFeature.tabularFigures()],
                    ),
                  ),
                ),
                IconButton(
                  onPressed: sensor.resetSteps,
                  tooltip: 'Reset steps',
                  visualDensity: VisualDensity.compact,
                  icon: const Icon(Icons.restart_alt),
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }
}

class _TelemetryTile extends StatelessWidget {
  final String label;
  final String value;
  final bool highlight;

  const _TelemetryTile({
    required this.label,
    required this.value,
    this.highlight = false,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Expanded(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.center,
        children: [
          Text(
            label,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: 4),
          Text(
            value,
            style: theme.textTheme.titleMedium?.copyWith(
              fontWeight: FontWeight.w600,
              color: highlight ? theme.colorScheme.primary : null,
              fontFeatures: const [FontFeature.tabularFigures()],
            ),
          ),
        ],
      ),
    );
  }
}

/// Hardware event rate shown next to each sensor; the model input is always
/// resampled to 50 Hz.
String _rate(double hz) => hz <= 0 ? '-- Hz' : '${hz.toStringAsFixed(0)} Hz';
