import 'package:flutter_test/flutter_test.dart';

import 'package:flutter_app/services/step_counter.dart';

void main() {
  final t0 = DateTime.fromMillisecondsSinceEpoch(0);
  DateTime at(int ms) => t0.add(Duration(milliseconds: ms));

  test('counts upward crossings with refractory cooldown', () {
    final c = StepCounter();
    c.addSample(1.0, 2, at(0));
    c.addSample(1.3, 2, at(20)); // step 1
    c.addSample(1.0, 2, at(40));
    c.addSample(1.3, 2, at(200)); // within 280 ms -> ignored
    c.addSample(1.0, 2, at(220));
    c.addSample(1.3, 2, at(320)); // step 2
    c.addSample(1.4, 2, at(340)); // still above, no new crossing
    expect(c.stepCount, 2);
  });

  test('ignores non-locomotive activities and resets', () {
    final c = StepCounter();
    c.addSample(1.0, 4, at(0));
    c.addSample(1.3, 4, at(20)); // Sitting
    c.addSample(1.0, -1, at(400));
    c.addSample(1.3, -1, at(420)); // no prediction yet
    expect(c.stepCount, 0);
    c.addSample(1.0, 3, at(800));
    c.addSample(1.3, 3, at(820)); // Jogging
    expect(c.stepCount, 1);
    c.reset();
    expect(c.stepCount, 0);
  });
}
