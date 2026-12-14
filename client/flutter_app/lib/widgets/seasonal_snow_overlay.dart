import 'dart:math' as math;

import 'package:flutter/scheduler.dart';
import 'package:material_ui/material_ui.dart';

/// Non-interactive snowfall drawn over the whole app. The ticker only runs
/// while [enabled] is true.
class SeasonalSnowOverlay extends StatefulWidget {
  final bool enabled;

  const SeasonalSnowOverlay({super.key, required this.enabled});

  @override
  State<SeasonalSnowOverlay> createState() => _SeasonalSnowOverlayState();
}

class _SeasonalSnowOverlayState extends State<SeasonalSnowOverlay>
    with SingleTickerProviderStateMixin {
  static const int _flakeCount = 42;

  late final List<_Flake> _flakes;
  final ValueNotifier<double> _seconds = ValueNotifier(0);
  Ticker? _ticker;

  @override
  void initState() {
    super.initState();
    final rng = math.Random(1225);
    _flakes = List.generate(_flakeCount, (_) => _Flake.random(rng));
    _sync();
  }

  @override
  void didUpdateWidget(SeasonalSnowOverlay oldWidget) {
    super.didUpdateWidget(oldWidget);
    if (oldWidget.enabled != widget.enabled) _sync();
  }

  void _sync() {
    if (widget.enabled) {
      _ticker ??= createTicker(
        (elapsed) => _seconds.value = elapsed.inMicroseconds / 1e6,
      );
      if (!_ticker!.isActive) _ticker!.start();
    } else {
      _ticker?.dispose();
      _ticker = null;
    }
  }

  @override
  void dispose() {
    _ticker?.dispose();
    _seconds.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (!widget.enabled) return const SizedBox.shrink();
    final dark = Theme.of(context).brightness == Brightness.dark;
    return IgnorePointer(
      ignoring: true,
      child: RepaintBoundary(
        child: CustomPaint(
          size: Size.infinite,
          painter: _SnowPainter(flakes: _flakes, seconds: _seconds, dark: dark),
        ),
      ),
    );
  }
}

class _Flake {
  static const double _minRadius = 1.3;
  static const double _maxRadius = 5.2;

  final bool crystal;
  final double radius;
  final double x0; // 0..1 of width
  final double y0; // 0..1 of height
  final double speed; // logical px / s
  final double swayAmp; // logical px
  final double swayFreq; // rad / s
  final double phase;
  final double spin; // rad / s

  _Flake({
    required this.crystal,
    required this.radius,
    required this.x0,
    required this.y0,
    required this.speed,
    required this.swayAmp,
    required this.swayFreq,
    required this.phase,
    required this.spin,
  });

  factory _Flake.random(math.Random rng) {
    final crystal = rng.nextDouble() < 0.3;
    final radius = crystal
        ? 3.5 + rng.nextDouble() * 1.7
        : 1.3 + rng.nextDouble() * 1.2;
    final depth = (radius - _minRadius) / (_maxRadius - _minRadius);
    return _Flake(
      crystal: crystal,
      radius: radius,
      x0: rng.nextDouble(),
      y0: rng.nextDouble(),
      // Larger (closer) flakes fall a bit faster.
      speed: 18 + depth * 22 + rng.nextDouble() * 10,
      swayAmp: 6 + rng.nextDouble() * 12,
      swayFreq: 0.4 + rng.nextDouble() * 0.6,
      phase: rng.nextDouble() * math.pi * 2,
      spin: (rng.nextBool() ? 1 : -1) * (0.2 + rng.nextDouble() * 0.4),
    );
  }

  /// 0 for the smallest dot, 1 for the largest crystal.
  double get depth => (radius - _minRadius) / (_maxRadius - _minRadius);
}

class _SnowPainter extends CustomPainter {
  static const Color _darkColor = Color(0xFFF0F7FF);
  static const Color _lightColor = Color(0xFF6E9BC5);

  final List<_Flake> flakes;
  final ValueNotifier<double> seconds;
  final bool dark;

  _SnowPainter({
    required this.flakes,
    required this.seconds,
    required this.dark,
  }) : super(repaint: seconds);

  @override
  void paint(Canvas canvas, Size size) {
    if (size.isEmpty) return;
    final t = seconds.value;
    final base = dark ? _darkColor : _lightColor;
    final minOpacity = dark ? 0.45 : 0.38;
    final maxOpacity = dark ? 0.70 : 0.58;
    final fill = Paint()..style = PaintingStyle.fill;
    final stroke = Paint()
      ..style = PaintingStyle.stroke
      ..strokeWidth = 1.0
      ..strokeCap = StrokeCap.round;

    for (final f in flakes) {
      final span = size.height + f.radius * 4;
      final y = (f.y0 * span + f.speed * t) % span - f.radius * 2;
      final x =
          f.x0 * size.width + math.sin(t * f.swayFreq + f.phase) * f.swayAmp;
      final color = base.withValues(
        alpha: minOpacity + (maxOpacity - minOpacity) * f.depth,
      );

      if (!f.crystal) {
        canvas.drawCircle(Offset(x, y), f.radius, fill..color = color);
        continue;
      }

      // Three thin strokes through the centre make a 6-pointed crystal.
      stroke.color = color;
      final angle = f.phase + f.spin * t;
      for (var i = 0; i < 3; i++) {
        final a = angle + i * math.pi / 3;
        final dx = math.cos(a) * f.radius;
        final dy = math.sin(a) * f.radius;
        canvas.drawLine(Offset(x - dx, y - dy), Offset(x + dx, y + dy), stroke);
      }
    }
  }

  @override
  bool shouldRepaint(_SnowPainter old) =>
      old.dark != dark || old.flakes != flakes;
}
