import 'dart:collection';

/// One resampled IMU frame on the uniform 50 Hz grid.
class ImuFrame {
  final int timestampUs;
  final double ax, ay, az;
  final double gx, gy, gz;

  const ImuFrame(
    this.timestampUs,
    this.ax,
    this.ay,
    this.az,
    this.gx,
    this.gy,
    this.gz,
  );
}

class _TimedVec {
  final int tUs;
  final double x, y, z;
  const _TimedVec(this.tUs, this.x, this.y, this.z);
}

/// Exponential moving average of the interval between sensor events,
/// reported as a rate in Hz. Intervals longer than [maxIntervalUs] (pauses)
/// are ignored so they don't drag the estimate down.
class SensorRateMeter {
  static const double _alpha = 0.05;
  final int maxIntervalUs;
  int? _lastUs;
  double? _emaIntervalUs;

  SensorRateMeter({this.maxIntervalUs = ImuResampler50Hz.maxGapUs});

  /// Measured event rate in Hz, or 0 before two events have arrived.
  double get rateHz =>
      (_emaIntervalUs == null || _emaIntervalUs! <= 0) ? 0.0 : 1e6 / _emaIntervalUs!;

  void add(int tUs) {
    final last = _lastUs;
    _lastUs = tUs;
    if (last == null) return;
    final dt = tUs - last;
    if (dt <= 0 || dt > maxIntervalUs) return;
    final ema = _emaIntervalUs;
    _emaIntervalUs = ema == null ? dt.toDouble() : ema + _alpha * (dt - ema);
  }

  void reset() {
    _lastUs = null;
    _emaIntervalUs = null;
  }
}

/// Turns accelerometer and gyroscope events with hardware timestamps into
/// frames on a uniform 50 Hz (20 ms) grid, whatever rate Android delivers.
///
/// The accelerometer drives the grid: each accelerometer event emits every
/// grid point it reaches or passes, with (ax, ay, az) linearly interpolated
/// between the two bracketing accelerometer samples. The gyroscope is
/// interpolated at the same grid time from a short timestamped history. It
/// falls back to the latest gyro sample when the gyro lags behind, and to
/// zeros before the first gyro event.
///
/// MotionSense windows are 128 samples at 50 Hz (2.56 s). Without this,
/// counting raw events at 100-200 Hz would make a window 0.64-1.28 s long.
class ImuResampler50Hz {
  static const int periodUs = 20000;

  /// A jump this large between the grid and a new accelerometer event (app
  /// paused, sensor stall) restarts the grid instead of backfilling frames.
  static const int maxGapUs = 200000;

  static const int _gyroHistoryLen = 64;

  _TimedVec? _prevAccel;
  int? _nextGridUs;
  final ListQueue<_TimedVec> _gyro = ListQueue<_TimedVec>(_gyroHistoryLen + 1);

  final SensorRateMeter accelRate = SensorRateMeter();
  final SensorRateMeter gyroRate = SensorRateMeter();

  /// Number of times the grid was restarted after a gap.
  int gapResets = 0;

  bool get gyroSeen => _gyro.isNotEmpty;

  void reset() {
    _prevAccel = null;
    _nextGridUs = null;
    _gyro.clear();
    accelRate.reset();
    gyroRate.reset();
    gapResets = 0;
  }

  void addGyro(int tUs, double x, double y, double z) {
    if (_gyro.isNotEmpty && tUs <= _gyro.last.tUs) return; // out of order
    gyroRate.add(tUs);
    _gyro.addLast(_TimedVec(tUs, x, y, z));
    while (_gyro.length > _gyroHistoryLen) {
      _gyro.removeFirst();
    }
  }

  /// Feeds one accelerometer event and returns the grid frames it completes
  /// (usually 0 or 1 at rates above 50 Hz, more when events are sparse).
  List<ImuFrame> addAccel(int tUs, double x, double y, double z) {
    final cur = _TimedVec(tUs, x, y, z);
    final prev = _prevAccel;
    if (prev != null && tUs <= prev.tUs) return const []; // out of order
    accelRate.add(tUs);

    var next = _nextGridUs;
    var from = prev ?? cur;
    if (next == null || tUs - next > maxGapUs) {
      if (next != null) gapResets++;
      next = tUs;
      from = cur;
    }

    final frames = <ImuFrame>[];
    while (next! <= tUs) {
      final span = tUs - from.tUs;
      final f = span <= 0 ? 1.0 : ((next - from.tUs) / span).clamp(0.0, 1.0);
      final g = _gyroAt(next);
      frames.add(ImuFrame(
        next,
        from.x + (cur.x - from.x) * f,
        from.y + (cur.y - from.y) * f,
        from.z + (cur.z - from.z) * f,
        g[0],
        g[1],
        g[2],
      ));
      next += periodUs;
    }
    _nextGridUs = next;
    _prevAccel = cur;
    return frames;
  }

  List<double> _gyroAt(int tUs) {
    if (_gyro.isEmpty) return const [0.0, 0.0, 0.0];
    final last = _gyro.last;
    if (tUs >= last.tUs) return [last.x, last.y, last.z];
    final first = _gyro.first;
    if (tUs <= first.tUs) return [first.x, first.y, first.z];

    _TimedVec? before;
    for (final s in _gyro) {
      if (s.tUs <= tUs) {
        before = s;
        continue;
      }
      final a = before!;
      final f = (tUs - a.tUs) / (s.tUs - a.tUs);
      return [
        a.x + (s.x - a.x) * f,
        a.y + (s.y - a.y) * f,
        a.z + (s.z - a.z) * f,
      ];
    }
    return [last.x, last.y, last.z];
  }
}
