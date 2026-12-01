import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';

import 'package:flutter_app/services/live_replay_buffer.dart';

Float32List _window(double v) => Float32List(128)..fillRange(0, 128, v);

void main() {
  test('per-class FIFO eviction and counts', () {
    final b = LiveReplayBuffer();
    for (var i = 0; i < LiveReplayBuffer.maxPerClass + 5; i++) {
      b.addWindow(4, _window(i.toDouble()));
    }
    b.addWindow(2, _window(-1));
    expect(b.countForClass(4), LiveReplayBuffer.maxPerClass);
    expect(b.countForClass(2), 1);
    expect(b.populatedClassCount, 2);
    expect(b.totalWindows, LiveReplayBuffer.maxPerClass + 1);
    expect(b.classCounts[0], 0);
    expect(b.canTrain, isTrue);

    final batch = b.buildShuffledBatch();
    final firstValues = <double>{
      for (var i = 0; i < batch.numSamples; i++)
        if (batch.labels[i] == 4) batch.flatX[i * 128],
    };
    expect(firstValues.contains(0.0), isFalse); // oldest windows evicted
    expect(firstValues.contains(34.0), isTrue);
  });

  test('guardrail and deterministic shuffle keep (X, y) pairs aligned', () {
    final b = LiveReplayBuffer();
    for (var i = 0; i < 10; i++) {
      b.addWindow(0, _window(100.0 + i));
    }
    expect(b.canTrain, isFalse);
    for (var i = 0; i < 10; i++) {
      b.addWindow(5, _window(500.0 + i));
    }
    expect(b.canTrain, isTrue);

    final a1 = b.buildShuffledBatch(7);
    final a2 = b.buildShuffledBatch(7);
    expect(a1.numSamples, 20);
    expect(a1.flatX, a2.flatX);
    expect(a1.labels, a2.labels);
    for (var i = 0; i < a1.numSamples; i++) {
      final v = a1.flatX[i * 128];
      expect(a1.labels[i], v >= 500 ? 5 : 0);
      expect(a1.flatX[i * 128 + 127], v);
    }

    b.clearClass(5);
    expect(b.canTrain, isFalse);
    b.clearAll();
    expect(b.totalWindows, 0);
  });
}
