import 'package:flutter_test/flutter_test.dart';

import 'package:flutter_app/services/fl_api_client.dart';

void main() {
  test('parses /api/v1/round/status payload', () {
    final s = RoundStatus.fromJson({
      'target_version': 11,
      'accepted_clients': 1,
      'min_clients': 3,
      'seconds_remaining': 21.4,
    });
    expect(s.targetVersion, 11);
    expect(s.acceptedClients, 1);
    expect(s.minClients, 3);
    expect(s.summary, 'Round v11: 1/3 clients (22s remaining)');
  });
}
