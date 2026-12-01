import 'package:package_info_plus/package_info_plus.dart';

/// Runtime app version from the platform (pubspec `version: X+N`).
class AppVersion {
  final String version;
  final String buildNumber;

  const AppVersion({required this.version, required this.buildNumber});

  static const unknown = AppVersion(version: 'unknown', buildNumber: '?');

  String get label => 'Version $version (build $buildNumber)';

  static Future<AppVersion> load() async {
    try {
      final info = await PackageInfo.fromPlatform();
      return AppVersion(version: info.version, buildNumber: info.buildNumber);
    } catch (_) {
      return unknown;
    }
  }
}
