import 'package:flutter_test/flutter_test.dart';
import 'package:material_ui/material_ui.dart';

import 'package:flutter_app/services/seasonal_controller.dart';
import 'package:flutter_app/widgets/seasonal_snow_overlay.dart';

void main() {
  test('snow season runs Dec 10 through Jan 10 inclusive', () {
    expect(isSnowSeason(DateTime(2026, 12, 9)), isFalse);
    expect(isSnowSeason(DateTime(2026, 12, 10)), isTrue);
    expect(isSnowSeason(DateTime(2026, 12, 31)), isTrue);
    expect(isSnowSeason(DateTime(2027, 1, 1)), isTrue);
    expect(isSnowSeason(DateTime(2027, 1, 10)), isTrue);
    expect(isSnowSeason(DateTime(2027, 1, 11)), isFalse);
  });

  for (final brightness in Brightness.values) {
    testWidgets('overlay animates and passes taps through ($brightness)', (
      tester,
    ) async {
      var taps = 0;
      Widget app(bool enabled) => MaterialApp(
        theme: ThemeData(brightness: brightness),
        home: Stack(
          children: [
            Center(
              child: ElevatedButton(
                onPressed: () => taps++,
                child: const Text('tap'),
              ),
            ),
            Positioned.fill(child: SeasonalSnowOverlay(enabled: enabled)),
          ],
        ),
      );

      await tester.pumpWidget(app(true));
      await tester.pump(const Duration(seconds: 2));
      expect(tester.hasRunningAnimations, isTrue);
      await tester.tap(find.text('tap'));
      expect(taps, 1);

      // Settles only if the snow ticker has stopped (the tap ripple ends).
      await tester.pumpWidget(app(false));
      await tester.pumpAndSettle();
      expect(tester.hasRunningAnimations, isFalse);
    });
  }
}
