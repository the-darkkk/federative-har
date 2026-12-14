import 'package:flutter_test/flutter_test.dart';

import 'package:flutter_app/core/native_har_bridge.dart';

// Golden values computed independently in Python (analytics/run_benchmarks.py
// uses the same generator), so a mismatch here breaks PC/phone parity.
void main() {
  test('LCG matches the C core sequence', () {
    final rng = PortableLcg(42);
    expect(
      [rng.nextUint32(), rng.nextUint32(), rng.nextUint32()],
      [1083814273, 378494188, 2479403867],
    );
  });

  test('Fisher-Yates shuffle matches the Python replay', () {
    final list = List<int>.generate(10, (i) => i);
    PortableLcg(7).shuffle(list);
    expect(list, [1, 9, 6, 5, 7, 0, 2, 4, 3, 8]);
  });

  test('seed is reduced to 32 bits', () {
    expect(PortableLcg(42 + (1 << 32)).nextUint32(), 1083814273);
  });

  test('parity windows are deterministic float32 values', () {
    final w = ImuParityWindows.generate();
    expect(w.accel.length, ImuParityWindows.count);
    expect(w.accel[0].length, HarConstants.windowLen * 3);
    expect(w.accel[0][0], -0.9906193017959595);
    expect(w.accel[0][1], -1.6474997997283936);
    expect(ImuParityWindows.generate().gyro[31], w.gyro[31]);
  });
}
