/// Threshold-crossing step detector on the gravity-normalized magnitude
/// stream `a_mag` (g units, ~50 Hz).
///
/// A step is an upward crossing of [thresholdG] that occurs at least
/// [refractoryMs] after the previous step, and only while the current
/// predicted activity is locomotive (Downstairs, Upstairs, Walking, Jogging).
class StepCounter {
  static const double thresholdG = 1.18;
  static const int refractoryMs = 280;

  /// Class indices 0..3 in HarConstants.classNames are locomotive.
  static bool isLocomotive(int activityIndex) =>
      activityIndex >= 0 && activityIndex <= 3;

  int _stepCount = 0;
  double _prevMagG = 0.0;
  int? _lastStepMicros;

  int get stepCount => _stepCount;

  /// Feeds one sample. Returns true when a step was counted.
  bool addSample(double magG, int activityIndex, DateTime timestamp) {
    final crossedUp = _prevMagG < thresholdG && magG >= thresholdG;
    _prevMagG = magG;
    if (!crossedUp || !isLocomotive(activityIndex)) return false;

    final nowMicros = timestamp.microsecondsSinceEpoch;
    final last = _lastStepMicros;
    if (last != null && nowMicros - last < refractoryMs * 1000) return false;

    _lastStepMicros = nowMicros;
    _stepCount++;
    return true;
  }

  void reset() {
    _stepCount = 0;
    _lastStepMicros = null;
  }
}
