import 'package:dynamic_color/dynamic_color.dart';
import 'package:material_ui/material_ui.dart';

import 'package:flutter_app/core/native_har_bridge.dart';
import 'package:flutter_app/screens/history_screen.dart';
import 'package:flutter_app/screens/settings_screen.dart';
import 'package:flutter_app/screens/monitor_screen.dart';
import 'package:flutter_app/screens/train_screen.dart';
import 'package:flutter_app/services/app_version.dart';
import 'package:flutter_app/services/comm_logger.dart';
import 'package:flutter_app/services/training_report.dart';
import 'package:flutter_app/services/dataset_manager.dart';
import 'package:flutter_app/services/fl_api_client.dart';
import 'package:flutter_app/services/model_manager.dart';
import 'package:flutter_app/services/round_status_tracker.dart';
import 'package:flutter_app/services/sensor_service.dart';
import 'package:flutter_app/services/seasonal_controller.dart';
import 'package:flutter_app/services/theme_controller.dart';
import 'package:flutter_app/widgets/seasonal_snow_overlay.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final themeController = ThemeController();
  await themeController.load();
  final seasonalController = SeasonalController();
  await seasonalController.load();
  final appVersion = await AppVersion.load();
  runApp(
    FederativeHarApp(
      themeController: themeController,
      seasonalController: seasonalController,
      appVersion: appVersion,
    ),
  );
}

class FederativeHarApp extends StatelessWidget {
  static const Color seedColor = Color(0xFF3F51B5);

  final ThemeController themeController;
  final SeasonalController seasonalController;
  final AppVersion appVersion;

  const FederativeHarApp({
    super.key,
    required this.themeController,
    required this.seasonalController,
    required this.appVersion,
  });

  /// Uses the Material You (Monet) scheme on Android 12+, otherwise a seed
  /// scheme (Android 10-11 have no dynamic palette).
  static ThemeData _buildTheme(
    ColorScheme? dynamicScheme,
    Brightness brightness,
  ) {
    final scheme =
        dynamicScheme?.harmonized() ??
        ColorScheme.fromSeed(seedColor: seedColor, brightness: brightness);
    return ThemeData(useMaterial3: true, colorScheme: scheme);
  }

  @override
  Widget build(BuildContext context) {
    return DynamicColorBuilder(
      builder: (ColorScheme? lightDynamic, ColorScheme? darkDynamic) {
        return ListenableBuilder(
          listenable: themeController,
          builder: (context, _) => MaterialApp(
            title: 'Federative HAR',
            debugShowCheckedModeBanner: false,
            theme: _buildTheme(lightDynamic, Brightness.light),
            darkTheme: _buildTheme(darkDynamic, Brightness.dark),
            themeMode: themeController.mode,
            builder: (context, child) => Stack(
              children: [
                ?child,
                Positioned.fill(
                  child: ListenableBuilder(
                    listenable: seasonalController,
                    builder: (context, _) => SeasonalSnowOverlay(
                      enabled: seasonalController.isSnowVisible,
                    ),
                  ),
                ),
              ],
            ),
            home: HomeShell(
              themeController: themeController,
              seasonalController: seasonalController,
              appVersion: appVersion,
            ),
          ),
        );
      },
    );
  }
}

class HomeShell extends StatefulWidget {
  final ThemeController themeController;
  final SeasonalController seasonalController;
  final AppVersion appVersion;

  const HomeShell({
    super.key,
    required this.themeController,
    required this.seasonalController,
    required this.appVersion,
  });

  @override
  State<HomeShell> createState() => _HomeShellState();
}

class _HomeShellState extends State<HomeShell> {
  int _selectedIndex = 0;

  late final CommLogger _logger;
  late final NativeHarBridge _bridge;
  late final ModelManager _modelManager;
  late final DatasetManager _datasetManager;
  late final FlApiClient _apiClient;
  late final RoundStatusTracker _roundTracker;
  late final SensorService _sensorService;
  late final TrainingReportStore _reportStore;

  bool _initialized = false;
  String? _initError;

  @override
  void initState() {
    super.initState();
    _logger = CommLogger();
    _logger.log('Federative HAR ${widget.appVersion.label} starting');
    _bootstrap();
  }

  Future<void> _bootstrap() async {
    try {
      _bridge = NativeHarBridge();
      _modelManager = ModelManager(bridge: _bridge, logger: _logger);
      _datasetManager = DatasetManager(logger: _logger);
      _reportStore = TrainingReportStore(logger: _logger);
      _apiClient = FlApiClient(modelManager: _modelManager, logger: _logger);
      _roundTracker = RoundStatusTracker(
        apiClient: _apiClient,
        modelManager: _modelManager,
        logger: _logger,
      );
      _sensorService = SensorService(
        bridge: _bridge,
        modelManager: _modelManager,
        logger: _logger,
      );

      await _modelManager.init();
      await _datasetManager.init();
      await _reportStore.init();
      _sensorService.start();

      if (mounted) {
        setState(() => _initialized = true);
      }
    } catch (e) {
      _logger.log('Initialization error: $e');
      if (mounted) {
        setState(() => _initError = e.toString());
      }
    }
  }

  @override
  void dispose() {
    if (_initialized) {
      _roundTracker.dispose();
      _sensorService.dispose();
      _datasetManager.dispose();
      _modelManager.dispose();
    }
    _logger.dispose();
    super.dispose();
  }

  @override
  Widget build(BuildContext context) {
    if (_initError != null) {
      return Scaffold(
        appBar: AppBar(title: const Text('Federative HAR')),
        body: Center(
          child: Padding(
            padding: const EdgeInsets.all(24),
            child: Text('Native initialization failed:\n$_initError'),
          ),
        ),
      );
    }

    if (!_initialized) {
      return const Scaffold(body: Center(child: CircularProgressIndicator()));
    }

    final screens = [
      MonitorScreen(
        modelManager: _modelManager,
        sensorService: _sensorService,
        datasetManager: _datasetManager,
        apiClient: _apiClient,
        logger: _logger,
      ),
      TrainScreen(
        active: _selectedIndex == 1,
        roundTracker: _roundTracker,
        reportStore: _reportStore,
        appVersion: widget.appVersion,
        modelManager: _modelManager,
        datasetManager: _datasetManager,
        sensorService: _sensorService,
        apiClient: _apiClient,
        logger: _logger,
      ),
      HistoryScreen(
        apiClient: _apiClient,
        modelManager: _modelManager,
        active: _selectedIndex == 2,
      ),
      SettingsScreen(
        roundTracker: _roundTracker,
        reportStore: _reportStore,
        modelManager: _modelManager,
        apiClient: _apiClient,
        logger: _logger,
        themeController: widget.themeController,
        seasonalController: widget.seasonalController,
        appVersion: widget.appVersion,
      ),
    ];

    return Scaffold(
      appBar: AppBar(title: const Text('Federative HAR')),
      body: IndexedStack(index: _selectedIndex, children: screens),
      bottomNavigationBar: NavigationBar(
        selectedIndex: _selectedIndex,
        onDestinationSelected: (idx) => setState(() => _selectedIndex = idx),
        destinations: const [
          NavigationDestination(
            icon: Icon(Icons.sensors_outlined),
            selectedIcon: Icon(Icons.sensors),
            label: 'Monitor',
          ),
          NavigationDestination(
            icon: Icon(Icons.model_training_outlined),
            selectedIcon: Icon(Icons.model_training),
            label: 'Train',
          ),
          NavigationDestination(
            icon: Icon(Icons.history_outlined),
            selectedIcon: Icon(Icons.history),
            label: 'History',
          ),
          NavigationDestination(
            icon: Icon(Icons.settings_outlined),
            selectedIcon: Icon(Icons.settings),
            label: 'Settings',
          ),
        ],
      ),
    );
  }
}
