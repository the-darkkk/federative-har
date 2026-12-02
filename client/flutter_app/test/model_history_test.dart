import 'package:flutter_test/flutter_test.dart';

import 'package:flutter_app/services/fl_api_client.dart';

void main() {
  test('parses /api/v1/models/history entry with naive UTC timestamp', () {
    final e = ModelHistoryEntry.fromJson({
      'version': 14,
      'in_dim': 128,
      'hid_dim': 64,
      'out_dim': 6,
      'weights_count': 8646,
      'sha256': 'abcdef0123456789',
      'val_accuracy': 0.558,
      'avg_local_loss': 0.91,
      'participants_count': 3,
      'total_samples': 5400,
      'created_at': '2026-12-01T22:24:54.969552',
    });
    expect(e.version, 14);
    expect(e.valAccuracy, closeTo(0.558, 1e-9));
    expect(e.participantsCount, 3);
    expect(e.avgLocalLoss, closeTo(0.91, 1e-9));
    expect(e.createdAt.toUtc(), DateTime.utc(2026, 12, 1, 22, 24, 54, 969, 552));
  });

  test('handles null accuracy and explicit zone', () {
    final e = ModelHistoryEntry.fromJson({
      'version': 0,
      'sha256': 'x',
      'val_accuracy': null,
      'avg_local_loss': 0,
      'participants_count': 0,
      'total_samples': 0,
      'created_at': '2026-12-01T10:00:00+02:00',
    });
    expect(e.valAccuracy, isNull);
    expect(e.avgLocalLoss, isNull); // v0 placeholder, no clients
    expect(e.createdAt.toUtc(), DateTime.utc(2026, 12, 1, 8));
  });
}
