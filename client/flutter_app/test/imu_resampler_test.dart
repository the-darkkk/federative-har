import 'package:flutter_test/flutter_test.dart';

import 'package:flutter_app/services/imu_resampler.dart';

void main() {
  const t0 = 1700000000000000; // epoch microseconds

  /// Feeds accelerometer events every [periodUs] with ax = time in seconds
  /// since t0, and returns all emitted frames.
  List<ImuFrame> feed(ImuResampler50Hz r, int periodUs, int count,
      {int startUs = t0}) {
    final frames = <ImuFrame>[];
    for (var i = 0; i < count; i++) {
      final t = startUs + i * periodUs;
      frames.addAll(r.addAccel(t, (t - t0) / 1e6, 1.0, 9.8));
    }
    return frames;
  }

  for (final hz in [50, 100, 200]) {
    test('$hz Hz input gives 128 frames per 2.56 s on a 20 ms grid', () {
      final r = ImuResampler50Hz();
      final period = 1000000 ~/ hz;
      final frames = feed(r, period, (2.56 * hz).round());
      expect(frames.length, 128);
      for (var i = 0; i < frames.length; i++) {
        expect(frames[i].timestampUs, t0 + i * ImuResampler50Hz.periodUs);
        // ax is a linear ramp of time, so interpolation must reproduce it.
        expect(frames[i].ax, closeTo(i * 0.02, 1e-9));
      }
      expect(r.accelRate.rateHz, closeTo(hz.toDouble(), 0.5));
    });
  }

  test('jittery input is interpolated onto the grid', () {
    final r = ImuResampler50Hz();
    final offsets = [0, 7000, 19000, 23000, 41000, 44000, 61000, 79000, 83000];
    final frames = <ImuFrame>[];
    for (final o in offsets) {
      frames.addAll(r.addAccel(t0 + o, o / 1e6, 0, 0));
    }
    expect(frames.map((f) => f.timestampUs - t0).toList(),
        [0, 20000, 40000, 60000, 80000]);
    for (final f in frames) {
      expect(f.ax, closeTo((f.timestampUs - t0) / 1e6, 1e-9));
    }
  });

  test('sparse input backfills interpolated frames', () {
    final r = ImuResampler50Hz();
    r.addAccel(t0, 0, 0, 0);
    final frames = r.addAccel(t0 + 100000, 10, 0, 0); // 100 ms later
    expect(frames.map((f) => f.timestampUs - t0).toList(),
        [20000, 40000, 60000, 80000, 100000]);
    expect(frames.map((f) => f.ax).toList(), [2, 4, 6, 8, 10]);
  });

  test('a gap over 200 ms restarts the grid instead of backfilling', () {
    final r = ImuResampler50Hz();
    feed(r, 10000, 10); // up to t0 + 90 ms, next grid at t0 + 100 ms
    final resume = t0 + 5000000; // 5 s later
    final frames = r.addAccel(resume, 1, 2, 3);
    expect(frames.length, 1);
    expect(frames.single.timestampUs, resume);
    expect(frames.single.ax, 1);
    expect(r.gapResets, 1);
    final next = r.addAccel(resume + 20000, 1, 2, 3);
    expect(next.single.timestampUs, resume + 20000);
  });

  test('gyro is zero before its first event', () {
    final r = ImuResampler50Hz();
    final f = r.addAccel(t0, 1, 2, 3).single;
    expect([f.gx, f.gy, f.gz], [0.0, 0.0, 0.0]);
    expect(r.gyroSeen, isFalse);
  });

  test('gyro is interpolated at the accelerometer grid time', () {
    final r = ImuResampler50Hz();
    r.addGyro(t0 - 5000, -0.5, 0, 1);
    r.addGyro(t0 + 5000, 0.5, 0, 1);
    r.addGyro(t0 + 15000, 1.5, 0, 1);
    r.addGyro(t0 + 25000, 2.5, 0, 1);
    final first = r.addAccel(t0, 0, 0, 0).single;
    expect(first.gx, closeTo(0.0, 1e-9));
    r.addAccel(t0 + 10000, 0, 0, 0);
    final second = r.addAccel(t0 + 20000, 0, 0, 0).single;
    expect(second.gx, closeTo(2.0, 1e-9));
    expect(second.gz, 1.0);
  });

  test('lagging gyro falls back to the latest sample', () {
    final r = ImuResampler50Hz();
    r.addGyro(t0 - 30000, 0.1, 0.2, 0.3);
    r.addGyro(t0 - 10000, 0.4, 0.5, 0.6);
    final f = r.addAccel(t0, 0, 0, 0).single;
    expect([f.gx, f.gy, f.gz], [0.4, 0.5, 0.6]);
  });

  test('out-of-order events are ignored', () {
    final r = ImuResampler50Hz();
    r.addAccel(t0, 0, 0, 0);
    expect(r.addAccel(t0 - 1000, 5, 5, 5), isEmpty);
    expect(r.addAccel(t0, 5, 5, 5), isEmpty);
    final f = r.addAccel(t0 + 20000, 2, 0, 0).single;
    expect(f.ax, 2);
  });

  test('rate meter ignores pauses', () {
    final m = SensorRateMeter();
    for (var i = 0; i < 50; i++) {
      m.add(t0 + i * 5000);
    }
    m.add(t0 + 10000000); // 10 s pause
    expect(m.rateHz, closeTo(200, 0.5));
  });
}
