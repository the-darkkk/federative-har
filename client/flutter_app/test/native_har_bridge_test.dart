import 'dart:io';
import 'dart:typed_data';

import 'package:flutter_app/core/native_har_bridge.dart';
import 'package:flutter_test/flutter_test.dart';

void main() {
  test('NativeHarBridge binds C99 symbols and runs preprocess, predict, and train', () {
    final dllFile = File('../../core/build/federative_har.dll');
    if (!dllFile.existsSync()) {
      markTestSkipped('Desktop shared library not built at ${dllFile.path}');
      return;
    }

    final bridge = NativeHarBridge(libraryPath: dllFile.path);
    expect(bridge.weightsLen(), 2438);
    expect(bridge.featureDim, 31);
    expect(bridge.windowLen, 128);

    final weights = bridge.initWeights(seed: 42);
    expect(weights.length, 2438);

    // Phone lying face up (Android +9.81 on z) while turning about z at 0.5 rad/s.
    final accel = List<double>.generate(128 * 3, (i) => (i % 3 == 2) ? 9.80665 : 0.0);
    final gyro = List<double>.generate(128 * 3, (i) => (i % 3 == 2) ? 0.5 : 0.0);
    final features = bridge.preprocessImuWindow(accel, gyro);
    expect(features.length, 31);
    expect(features.every((f) => f.isFinite), isTrue);
    expect(features[0], closeTo(1.0, 1e-5)); // mean |a|
    expect(features[5], closeTo(0.0, 1e-6)); // range |a|
    // Flipped to the iOS convention of the training data: gravity z = -1.
    expect(features[16], closeTo(0.0, 1e-6));
    expect(features[17], closeTo(0.0, 1e-6));
    expect(features[18], closeTo(-1.0, 1e-5));
    expect(features[19], closeTo(0.5, 1e-6)); // mean |w|
    expect(features[30], closeTo(0.5, 1e-6)); // RMS wz

    // Before the first gyroscope event the buffer holds zeros.
    final still = bridge.preprocessImuWindow(accel, List<double>.filled(128 * 3, 0.0));
    expect(still.sublist(19).every((f) => f.abs() < 1e-3), isTrue);

    final probs = bridge.predict(weights, features);
    expect(probs.length, 6);
    final sum = probs.reduce((a, b) => a + b);
    expect(sum, closeTo(1.0, 1e-5));

    final flatFeatures = Float32List(31 * 2);
    flatFeatures.setRange(0, 31, features);
    flatFeatures.setRange(31, 62, still);
    final labels = Int32List.fromList([0, 1]);

    final result = bridge.trainEpochs(
      initialWeights: weights,
      flatFeatures: flatFeatures,
      labels: labels,
      epochs: 3,
      batchSize: 2,
      lr: 0.05,
    );
    expect(result.finalLoss.isFinite, isTrue);
    expect(result.updatedWeights.length, 2438);
  });
}
