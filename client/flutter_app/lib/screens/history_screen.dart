import 'dart:math' as math;

import 'package:flutter/foundation.dart' show listEquals;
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
          final accCount = entries.where((e) => e.valAccuracy != null).length;
          final lossCount = entries.where((e) => e.avgLocalLoss != null).length;
          if (accCount >= 2 || lossCount >= 2) {
            children
              ..add(_buildChartCard(theme, entries))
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

  Widget _buildChartCard(ThemeData theme, List<ModelHistoryEntry> entries) {
    final scheme = theme.colorScheme;
    final accColor = scheme.primary;
    final lossColor = _lossColorFor(scheme);
    final active = widget.modelManager.source == 'server'
        ? widget.modelManager.version
        : null;
    final acc = entries.where((e) => e.valAccuracy != null).toList();
    final loss = entries.where((e) => e.avgLocalLoss != null).toList();

    return Card(
      elevation: 0,
      color: scheme.surfaceContainerHighest.withAlpha(120),
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Wrap(
              spacing: 16,
              runSpacing: 4,
              crossAxisAlignment: WrapCrossAlignment.center,
              children: [
                Text('Training Progress', style: theme.textTheme.titleSmall),
                _LegendItem(color: accColor, label: 'Val Accuracy (%)'),
                _LegendItem(color: lossColor, label: 'Avg Loss'),
              ],
            ),
            const SizedBox(height: 12),
            SizedBox(
              height: 190,
              width: double.infinity,
              child: CustomPaint(
                painter: _HistoryChartPainter(
                  accuracy: _Series(
                    [for (final e in acc) e.version],
                    [for (final e in acc) e.valAccuracy! * 100],
                    accColor,
                  ),
                  loss: _Series(
                    [for (final e in loss) e.version],
                    [for (final e in loss) e.avgLocalLoss!],
                    lossColor,
                  ),
                  activeVersion: active,
                  markerColor: scheme.onSurface,
                  gridColor: scheme.outlineVariant,
                  labelStyle: theme.textTheme.labelSmall!.copyWith(
                    color: scheme.onSurfaceVariant,
                    fontSize: 10,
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
                  value: e.avgLocalLoss?.toStringAsFixed(4) ?? '--',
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

class _LegendItem extends StatelessWidget {
  final Color color;
  final String label;

  const _LegendItem({required this.color, required this.label});

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Row(
      mainAxisSize: MainAxisSize.min,
      children: [
        Container(
          width: 14,
          height: 3,
          decoration: BoxDecoration(
            color: color,
            borderRadius: BorderRadius.circular(2),
          ),
        ),
        const SizedBox(width: 6),
        Text(
          label,
          style: theme.textTheme.labelSmall?.copyWith(
            color: theme.colorScheme.onSurfaceVariant,
          ),
        ),
      ],
    );
  }
}

/// Picks a loss color that stays distinguishable from the accuracy line:
/// tertiary normally, error when a dynamic (Monet) palette makes tertiary
/// too close to primary.
Color _lossColorFor(ColorScheme scheme) {
  final p = scheme.primary;
  final t = scheme.tertiary;
  final dr = p.r - t.r, dg = p.g - t.g, db = p.b - t.b;
  final distance = math.sqrt(dr * dr + dg * dg + db * db); // 0..~1.73
  return distance < 0.25 ? scheme.error : t;
}

/// One plotted series: (version, value) pairs sorted by version.
class _Series {
  final List<int> versions;
  final List<double> values;
  final Color color;

  const _Series(this.versions, this.values, this.color);

  bool get isEmpty => versions.isEmpty;
}

/// Y-axis range that is never degenerate (max > min, all finite).
class _AxisRange {
  final double min;
  final double max;

  const _AxisRange(this.min, this.max);

  double get span => max - min;

  /// Accuracy in percent: whole 5% steps with padding, clamped to 0..100.
  factory _AxisRange.percent(List<double> values) {
    if (values.isEmpty) return const _AxisRange(0, 100);
    final lo = values.reduce(math.min);
    final hi = values.reduce(math.max);
    var min = math.max(0.0, (lo / 5).floor() * 5 - 5.0);
    var max = math.min(100.0, (hi / 5).ceil() * 5 + 5.0);
    if (max - min < 10) {
      max = math.min(100.0, min + 10);
      min = math.max(0.0, max - 10);
    }
    return _AxisRange(min, max);
  }

  /// Loss: 10% padding around the data, floored at 0.
  factory _AxisRange.loss(List<double> values) {
    if (values.isEmpty) return const _AxisRange(0, 1);
    final lo = values.reduce(math.min);
    final hi = values.reduce(math.max);
    var pad = (hi - lo) * 0.1;
    if (pad <= 0) pad = math.max(hi.abs() * 0.1, 0.05);
    final min = math.max(0.0, lo - pad);
    var max = hi + pad;
    if (!(max > min)) max = min + 1; // also catches NaN
    return _AxisRange(min, max);
  }
}

/// Dual-axis line chart: validation accuracy (left, %) and average local
/// loss (right) per model version.
class _HistoryChartPainter extends CustomPainter {
  final _Series accuracy; // percent
  final _Series loss;
  final int? activeVersion;
  final Color markerColor;
  final Color gridColor;
  final TextStyle labelStyle;

  _HistoryChartPainter({
    required this.accuracy,
    required this.loss,
    required this.activeVersion,
    required this.markerColor,
    required this.gridColor,
    required this.labelStyle,
  });

  static const double _leftPad = 34;
  static const double _rightPad = 34;
  static const double _bottomPad = 20;
  static const double _topPad = 8;
  static const int _gridLines = 4;

  @override
  void paint(Canvas canvas, Size size) {
    final plot = Rect.fromLTRB(
      _leftPad,
      _topPad,
      size.width - _rightPad,
      size.height - _bottomPad,
    );
    if (plot.width <= 0 || plot.height <= 0) return;

    final allVersions = <int>{...accuracy.versions, ...loss.versions}.toList()
      ..sort();
    if (allVersions.isEmpty) return;
    final minX = allVersions.first.toDouble();
    final spanX = math.max(1.0, allVersions.last - minX);
    double xOf(int version) =>
        plot.left + (version - minX) / spanX * plot.width;

    final accRange = _AxisRange.percent(accuracy.values);
    final lossRange = _AxisRange.loss(loss.values);
    double yOf(double v, _AxisRange r) =>
        plot.bottom - (v - r.min) / r.span * plot.height;

    final gridPaint = Paint()
      ..color = gridColor
      ..strokeWidth = 1;
    for (var g = 0; g <= _gridLines; g++) {
      final f = g / _gridLines;
      final y = plot.bottom - f * plot.height;
      canvas.drawLine(Offset(plot.left, y), Offset(plot.right, y), gridPaint);
      if (!accuracy.isEmpty) {
        _drawText(
          canvas,
          '${(accRange.min + f * accRange.span).round()}%',
          Offset(plot.left - 4, y),
          align: _Align.right,
          color: accuracy.color,
        );
      }
      if (!loss.isEmpty) {
        _drawText(
          canvas,
          (lossRange.min + f * lossRange.span).toStringAsFixed(2),
          Offset(plot.right + 4, y),
          align: _Align.left,
          color: loss.color,
        );
      }
    }

    // X labels: up to ~5 evenly spaced versions plus the last one.
    final labelStep = math.max(1, (allVersions.length / 5).ceil());
    for (var i = 0; i < allVersions.length; i++) {
      final isLast = i == allVersions.length - 1;
      if (i % labelStep != 0 && !isLast) continue;
      // Skip a label that would collide with the last one.
      if (!isLast && allVersions.length - 1 - i < labelStep / 2) continue;
      final v = allVersions[i];
      _drawText(canvas, 'v$v', Offset(xOf(v), plot.bottom + 10));
    }

    _drawSeries(canvas, loss, (v) => yOf(v, lossRange), xOf, strokeWidth: 2);
    _drawSeries(canvas, accuracy, (v) => yOf(v, accRange), xOf);
  }

  void _drawSeries(
    Canvas canvas,
    _Series s,
    double Function(double) yOf,
    double Function(int) xOf, {
    double strokeWidth = 2.5,
  }) {
    if (s.isEmpty) return;
    final points = [
      for (var i = 0; i < s.versions.length; i++)
        Offset(xOf(s.versions[i]), yOf(s.values[i])),
    ];
    if (points.any((p) => !p.dx.isFinite || !p.dy.isFinite)) return;

    if (points.length >= 2) {
      final path = Path()..moveTo(points.first.dx, points.first.dy);
      for (final p in points.skip(1)) {
        path.lineTo(p.dx, p.dy);
      }
      canvas.drawPath(
        path,
        Paint()
          ..color = s.color
          ..style = PaintingStyle.stroke
          ..strokeWidth = strokeWidth
          ..strokeJoin = StrokeJoin.round,
      );
    }

    final dot = Paint()..color = s.color;
    final ring = Paint()
      ..color = markerColor
      ..style = PaintingStyle.stroke
      ..strokeWidth = 2;
    for (var i = 0; i < points.length; i++) {
      canvas.drawCircle(points[i], 3, dot);
      if (s.versions[i] == activeVersion) canvas.drawCircle(points[i], 6, ring);
    }
  }

  void _drawText(
    Canvas canvas,
    String text,
    Offset anchor, {
    _Align align = _Align.center,
    Color? color,
  }) {
    final tp = TextPainter(
      text: TextSpan(
        text: text,
        style: color == null ? labelStyle : labelStyle.copyWith(color: color),
      ),
      textDirection: TextDirection.ltr,
    )..layout();
    final dx = switch (align) {
      _Align.left => anchor.dx,
      _Align.right => anchor.dx - tp.width,
      _Align.center => anchor.dx - tp.width / 2,
    };
    tp.paint(canvas, Offset(dx, anchor.dy - tp.height / 2));
  }

  @override
  bool shouldRepaint(_HistoryChartPainter old) =>
      !listEquals(old.accuracy.versions, accuracy.versions) ||
      !listEquals(old.accuracy.values, accuracy.values) ||
      !listEquals(old.loss.versions, loss.versions) ||
      !listEquals(old.loss.values, loss.values) ||
      old.accuracy.color != accuracy.color ||
      old.loss.color != loss.color ||
      old.activeVersion != activeVersion ||
      old.markerColor != markerColor ||
      old.gridColor != gridColor ||
      old.labelStyle != labelStyle;
}

enum _Align { left, center, right }
