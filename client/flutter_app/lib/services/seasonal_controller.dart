import 'package:material_ui/material_ui.dart';
import 'package:shared_preferences/shared_preferences.dart';

/// True from December 10 through January 10 inclusive.
bool isSnowSeason([DateTime? now]) {
  final date = now ?? DateTime.now();
  return (date.month == 12 && date.day >= 10) ||
      (date.month == 1 && date.day <= 10);
}

/// Persists the seasonal snowfall preference (on by default).
class SeasonalController extends ChangeNotifier {
  static const String _prefsKey = 'snow_enabled';

  bool _snowEnabled = true;

  bool get snowEnabled => _snowEnabled;
  bool get isSnowSeasonActive => isSnowSeason();
  bool get isSnowVisible => isSnowSeasonActive && snowEnabled;

  Future<void> load() async {
    final prefs = await SharedPreferences.getInstance();
    _snowEnabled = prefs.getBool(_prefsKey) ?? true;
    notifyListeners();
  }

  Future<void> setSnowEnabled(bool value) async {
    if (value == _snowEnabled) return;
    _snowEnabled = value;
    notifyListeners();
    final prefs = await SharedPreferences.getInstance();
    await prefs.setBool(_prefsKey, value);
  }
}
