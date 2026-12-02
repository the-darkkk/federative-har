import 'dart:convert';
import 'dart:io';

import 'package:flutter_test/flutter_test.dart';
import 'package:http/http.dart' as http;
import 'package:http/testing.dart';
import 'package:material_ui/material_ui.dart';

import 'package:flutter_app/core/native_har_bridge.dart';
import 'package:flutter_app/screens/history_screen.dart';
import 'package:flutter_app/services/comm_logger.dart';
import 'package:flutter_app/services/fl_api_client.dart';
import 'package:flutter_app/services/model_manager.dart';

Map<String, dynamic> _entry(int v, double? acc, double loss, int clients) => {
  'version': v,
  'sha256': 'abcdef0123456789abcdef',
  'val_accuracy': acc,
  'avg_local_loss': loss,
  'participants_count': clients,
  'total_samples': clients * 1000,
  'created_at': '2026-12-01T22:0$v:00.000000',
};

void main() {
  final dll = File('../../core/build/federative_har.dll');

  Future<void> pumpHistory(
    WidgetTester tester,
    List<Map<String, dynamic>> payload,
  ) async {
    tester.view.physicalSize = const Size(360, 800);
    tester.view.devicePixelRatio = 1.0;
    addTearDown(tester.view.reset);

    final logger = CommLogger();
    final mm = ModelManager(
      bridge: NativeHarBridge(libraryPath: dll.path),
      logger: logger,
    );
    final api = FlApiClient(
      modelManager: mm,
      logger: logger,
      httpClient: MockClient(
        (_) async => http.Response(jsonEncode(payload), 200),
      ),
    );
    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: HistoryScreen(apiClient: api, modelManager: mm, active: true),
        ),
      ),
    );
    await tester.pumpAndSettle();
  }

  testWidgets('dual-series chart renders edge cases at 360dp', (tester) async {
    if (!dll.existsSync()) {
      markTestSkipped('Desktop shared library not built');
      return;
    }
    // v0 placeholder loss, single loss point, identical accuracies.
    await pumpHistory(tester, [_entry(0, 0.5, 0.0, 0), _entry(1, 0.5, 0.8, 3)]);
    expect(tester.takeException(), isNull);
    expect(find.text('Avg Loss'), findsWidgets);
    expect(find.text('Val Accuracy (%)'), findsOneWidget);
    expect(find.byType(CustomPaint), findsWidgets);

    // Many versions, null accuracy gaps, flat loss.
    await pumpHistory(tester, [
      _entry(0, null, 0.0, 0),
      for (var v = 1; v <= 9; v++)
        _entry(v, v.isEven ? null : 0.3 + v / 20, 1.0, 3),
    ]);
    expect(tester.takeException(), isNull);
  });
}
