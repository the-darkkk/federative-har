import 'dart:math' as math;

import 'package:material_ui/material_ui.dart';

import 'package:flutter_app/services/fl_api_client.dart';
import 'package:flutter_app/services/model_manager.dart';

class HistoryScreen extends StatefulWidget {
  final FlApiClient apiClient;
  final ModelManager modelManager;

  /// True while this tab is visible; the first activation triggers a fetch.
  final bool active;

  const HistoryScreen({
    super.key,
    required this.apiClient,
    required this.modelManager,
    required this.active,
  });

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  List<ModelHistoryEntry>? _entries;
  String? _error;
  bool _loading = false;
  int _loadedForVersion = -1;

  @override
  void initState() {
    super.initState();
    widget.modelManager.addListener(_onModelChanged);
    if (widget.active) _load();
  }

  @override
  void didUpdateWidget(HistoryScreen oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (widget.active && !oldWidget.active && _needsReload) _load();
  }

  @override
  void dispose() {
    widget.modelManager.removeListener(_onModelChanged);
    super.dispose();
  }

  bool get _needsReload =>
      _entries == null || _loadedForVersion != widget.modelManager.version;

  void _onModelChanged() {
    if (widget.active && _entries != null && _needsReload) _load();
  }

  Future<void> _load() async {
    if (_loading) return;
    setState(() {
      _loading = true;
      _error = null;
    });
    final version = widget.modelManager.version;
    try {
      final entries = await widget.apiClient.fetchModelHistory(
        widget.modelManager.serverUrl,
      );
      if (!mounted) return;
      setState(() {
        _entries = entries;
        _loadedForVersion = version;
      });
    } catch (e) {
      if (!mounted) return;
      setState(() => _error = e.toString());
    } finally {
      if (mounted) setState(() => _loading = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final entries = _entries;
    return ListenableBuilder(
      listenable: widget.modelManager,
      builder: (context, _) {
        final children = <Widget>[];
        if (entries == null || entries.isEmpty) {
          children.add(_buildEmptyState(theme, entries == null));
        } else {
          children
            ..add(_buildSummaryCard(theme, entries))
            ..add(const SizedBox(height: 12));
          final accPoints = entries
              .where((e) => e.valAccuracy != null)
              .toList();
          if (accPoints.length >= 2) {
            children
              ..add(_buildChartCard(theme, accPoints))
              ..add(const SizedBox(height: 12));
          }
          for (final e in entries.reversed) {
            children.add(_buildVersionCard(theme, e));
          }
        }

        return RefreshIndicator(
          onRefresh: _load,
          child: ListView(
            physics: const AlwaysScrollableScrollPhysics(),
            padding: const EdgeInsets.all(16),
            children: [
              if (_loading) ...[
                const LinearProgressIndicator(),
                const SizedBox(height: 8),
              ],
              if (_error != null && entries != null) ...[
                Text(
                  'Refresh failed, showing cached history.',
                  style: theme.textTheme.bodySmall?.copyWith(
                    color: theme.colorScheme.error,
                  ),
                ),
                const SizedBox(height: 8),
              ],
              ...children,
            ],
          ),
        );
      },
    );
  }

  Widget _buildEmptyState(ThemeData theme, bool neverLoaded) {
    final offline = _error != null;
    final String message;
    if (offline) {
      message =
          'Server unreachable at ${widget.modelManager.serverUrl}.\n'
          'Check the URL on the Logs & Server tab.';
    } else if (neverLoaded) {
      message = 'Loading model history...';
    } else {
      message = 'The server has no model versions yet.';
    }
    return Card(
      elevation: 0,
      color: theme.colorScheme.surfaceContainerHighest.withAlpha(120),
      child: Padding(
        padding: const EdgeInsets.all(24),
        child: Column(
          children: [
            Icon(
              offline ? Icons.cloud_off : Icons.history,
              size: 40,
              color: theme.colorScheme.onSurfaceVariant,
            ),
            const SizedBox(height: 12),
            Text(
              message,
              textAlign: TextAlign.center,
              style: theme.textTheme.bodyMedium,
            ),
            const SizedBox(height: 12),
            FilledButton.tonalIcon(
              onPressed: _loading ? null : _load,
              icon: const Icon(Icons.refresh),
              label: const Text('Retry'),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildSummaryCard(ThemeData theme, List<ModelHistoryEntry> entries) {
    final withAcc = entries.where((e) => e.valAccuracy != null).toList();
    final first = withAcc.isNotEmpty ? withAcc.first : null;
    final last = withAcc.isNotEmpty ? withAcc.last : null;
    final delta = (first != null && last != null && first != last)
        ? (last.valAccuracy! - first.valAccuracy!) * 100
        : null;
    final deltaText = delta == null
        ? '--'
        : '${delta >= 0 ? '+' : ''}${delta.toStringAsFixed(1)}%';
    final deltaColor = delta == null
        ? null
        : delta >= 0
        ? theme.colorScheme.primary
        : theme.colorScheme.error;

    return Card(
      elevation: 0,
      color: theme.colorScheme.primaryContainer.withAlpha(90),
      child: Padding(
        padding: const EdgeInsets.fromLTRB(16, 12, 8, 16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Expanded(
                  child: Text(
                    'Model History',
                    style: theme.textTheme.titleMedium,
                  ),
                ),
                IconButton(
                  onPressed: _loading ? null : _load,
                  tooltip: 'Refresh',
                  icon: const Icon(Icons.refresh),
                ),
              ],
            ),
            const SizedBox(height: 4),
            Row(
              children: [
                _MetricTile(
                  label: 'Versions',
                  value: 'v${entries.first.version}-v${entries.last.version}',
                  caption: '${entries.length} total',
                ),
                _MetricTile(
                  label: 'Latest Acc',
                  value: last == null ? '--' : _pct(last.valAccuracy),
                  caption: last == null ? '' : 'v${last.version}',
                ),
                _MetricTile(
                  label: 'Change',
                  value: deltaText,
                  valueColor: deltaColor,
                  caption: first == null ? '' : 'since v${first.version}',
                ),
              ],
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildChartCard(ThemeData theme, List<ModelHistoryEntry> points) {
    final active = widget.modelManager.source == 'server'
        ? widget.modelManager.version
        : null;
    return Card(
      elevation: 0,
      color: theme.colorScheme.surfaceContainerHighest.withAlpha(120),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Text('Validation Accuracy', style: theme.textTheme.titleSmall),
            const SizedBox(height: 12),
            SizedBox(
              height: 180,
              width: double.infinity,
              child: CustomPaint(
                painter: _AccuracyChartPainter(
                  versions: [for (final p in points) p.version],
                  accuracies: [for (final p in points) p.valAccuracy! * 100],
                  activeVersion: active,
                  lineColor: theme.colorScheme.primary,
                  activeColor: theme.colorScheme.tertiary,
                  gridColor: theme.colorScheme.outlineVariant,
                  labelStyle: theme.textTheme.labelSmall!.copyWith(
                    color: theme.colorScheme.onSurfaceVariant,
                  ),
                ),
              ),
            ),
          ],
        ),
      ),
    );
  }

  Widget _buildVersionCard(ThemeData theme, ModelHistoryEntry e) {
    final model = widget.modelManager;
    final isActive = model.source == 'server' && model.version == e.version;
    final scheme = theme.colorScheme;
    return Card(
      elevation: 0,
      color: isActive
          ? scheme.secondaryContainer
          : scheme.surfaceContainerHighest.withAlpha(90),
      child: Padding(
        padding: const EdgeInsets.all(14),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Text(
                  'v${e.version}',
                  style: theme.textTheme.titleMedium?.copyWith(
                    fontWeight: FontWeight.w700,
                  ),
                ),
                if (isActive) ...[
                  const SizedBox(width: 8),
                  Container(
                    padding: const EdgeInsets.symmetric(
                      horizontal: 8,
                      vertical: 2,
                    ),
                    decoration: BoxDecoration(
                      color: scheme.primary,
                      borderRadius: BorderRadius.circular(10),
                    ),
                    child: Text(
                      'Active',
                      style: theme.textTheme.labelSmall?.copyWith(
                        color: scheme.onPrimary,
                        fontWeight: FontWeight.w600,
                      ),
                    ),
                  ),
                ],
                const Spacer(),
                Text(
                  _formatTimestamp(e.createdAt),
                  style: theme.textTheme.labelSmall?.copyWith(
                    color: scheme.onSurfaceVariant,
                  ),
                ),
              ],
            ),
            const SizedBox(height: 10),
            Row(
              children: [
                _MetricTile(label: 'Val Accuracy', value: _pct(e.valAccuracy)),
                _MetricTile(
                  label: 'Avg Loss',
                  value: e.avgLocalLoss.toStringAsFixed(4),
                ),
                _MetricTile(label: 'Clients', value: '${e.participantsCount}'),
                _MetricTile(label: 'Samples', value: '${e.totalSamples}'),
              ],
            ),
            const SizedBox(height: 8),
            Text(
              'SHA-256 ${e.sha256.substring(0, math.min(12, e.sha256.length))}',
              style: theme.textTheme.labelSmall?.copyWith(
                fontFamily: 'monospace',
                color: scheme.onSurfaceVariant,
              ),
            ),
          ],
        ),
      ),
    );
  }

  static String _pct(double? v) =>
      v == null ? '--' : '${(v * 100).toStringAsFixed(1)}%';

  static String _formatTimestamp(DateTime t) {
    String two(int n) => n.toString().padLeft(2, '0');
    return '${t.year}-${two(t.month)}-${two(t.day)} '
        '${two(t.hour)}:${two(t.minute)}';
  }
}

class _MetricTile extends StatelessWidget {
  final String label;
  final String value;
  final String? caption;
  final Color? valueColor;

  const _MetricTile({
    required this.label,
    required this.value,
    this.caption,
    this.valueColor,
  });

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Expanded(
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          Text(
            label,
            overflow: TextOverflow.ellipsis,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
          const SizedBox(height: 2),
          FittedBox(
            fit: BoxFit.scaleDown,
            alignment: Alignment.centerLeft,
            child: Text(
              value,
              style: theme.textTheme.titleSmall?.copyWith(
                fontWeight: FontWeight.w700,
                color: valueColor,
                fontFeatures: const [FontFeature.tabularFigures()],
              ),
            ),
          ),
          if (caption != null && caption!.isNotEmpty)
            Text(
              caption!,
              overflow: TextOverflow.ellipsis,
              style: theme.textTheme.labelSmall?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
        ],
      ),
    );
  }
}

/// Minimal line chart of validation accuracy (%) per model version.
class _AccuracyChartPainter extends CustomPainter {
  final List<int> versions;
  final List<double> accuracies; // percent
  final int? activeVersion;
  final Color lineColor;
  final Color activeColor;
  final Color gridColor;
  final TextStyle labelStyle;

  _AccuracyChartPainter({
    required this.versions,
    required this.accuracies,
    required this.activeVersion,
    required this.lineColor,
    required this.activeColor,
    required this.gridColor,
    required this.labelStyle,
  });

  static const double _leftPad = 36;
  static const double _bottomPad = 20;
  static const double _topPad = 8;
  static const double _rightPad = 8;

  @override
  void paint(Canvas canvas, Size size) {
    final plot = Rect.fromLTRB(
      _leftPad,
      _topPad,
      size.width - _rightPad,
      size.height - _bottomPad,
    );

    // Y range: data range padded to whole 5% steps, clamped to 0..100.
    var minY = accuracies.reduce(math.min);
    var maxY = accuracies.reduce(math.max);
    minY = math.max(0, (minY / 5).floor() * 5 - 5).toDouble();
    maxY = math.min(100, (maxY / 5).ceil() * 5 + 5).toDouble();
    if (maxY - minY < 10) maxY = math.min(100, minY + 10);

    final minX = versions.first.toDouble();
    final maxX = versions.last.toDouble();
    final spanX = math.max(1.0, maxX - minX);

    Offset toPoint(int i) => Offset(
      plot.left + (versions[i] - minX) / spanX * plot.width,
      plot.bottom - (accuracies[i] - minY) / (maxY - minY) * plot.height,
    );

    final gridPaint = Paint()
      ..color = gridColor
      ..strokeWidth = 1;
    const gridLines = 4;
    for (var g = 0; g <= gridLines; g++) {
      final y = plot.bottom - g / gridLines * plot.height;
      canvas.drawLine(Offset(plot.left, y), Offset(plot.right, y), gridPaint);
      final value = minY + g / gridLines * (maxY - minY);
      _drawText(
        canvas,
        '${value.round()}%',
        Offset(plot.left - 4, y),
        alignRight: true,
      );
    }

    // X labels: first, last and up to 4 evenly spaced versions in between.
    final labelStep = math.max(1, (versions.length / 5).ceil());
    for (var i = 0; i < versions.length; i++) {
      if (i % labelStep != 0 && i != versions.length - 1) continue;
      final p = toPoint(i);
      _drawText(canvas, 'v${versions[i]}', Offset(p.dx, plot.bottom + 10));
    }

    final path = Path()..moveTo(toPoint(0).dx, toPoint(0).dy);
    for (var i = 1; i < versions.length; i++) {
      final p = toPoint(i);
      path.lineTo(p.dx, p.dy);
    }
    canvas.drawPath(
      path,
      Paint()
        ..color = lineColor
        ..style = PaintingStyle.stroke
        ..strokeWidth = 2.5
        ..strokeJoin = StrokeJoin.round,
    );

    final dotPaint = Paint()..color = lineColor;
    final activePaint = Paint()..color = activeColor;
    for (var i = 0; i < versions.length; i++) {
      final isActive = versions[i] == activeVersion;
      canvas.drawCircle(
        toPoint(i),
        isActive ? 5.5 : 3,
        isActive ? activePaint : dotPaint,
      );
    }
  }

  void _drawText(
    Canvas canvas,
    String text,
    Offset anchor, {
    bool alignRight = false,
  }) {
    final tp = TextPainter(
      text: TextSpan(text: text, style: labelStyle),
      textDirection: TextDirection.ltr,
    )..layout();
    final dx = alignRight ? anchor.dx - tp.width : anchor.dx - tp.width / 2;
    tp.paint(canvas, Offset(dx, anchor.dy - tp.height / 2));
  }

  @override
  bool shouldRepaint(_AccuracyChartPainter old) =>
      old.versions != versions ||
      old.accuracies != accuracies ||
      old.activeVersion != activeVersion ||
      old.lineColor != lineColor ||
      old.gridColor != gridColor;
}
