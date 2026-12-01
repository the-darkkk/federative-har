import 'package:material_ui/material_ui.dart';

import 'package:flutter_app/core/native_har_bridge.dart';
import 'package:flutter_app/screens/logs_server_screen.dart';
import 'package:flutter_app/screens/monitor_screen.dart';
import 'package:flutter_app/screens/train_screen.dart';
import 'package:flutter_app/services/comm_logger.dart';
import 'package:flutter_app/services/dataset_manager.dart';
import 'package:flutter_app/services/fl_api_client.dart';
import 'package:flutter_app/services/model_manager.dart';
import 'package:flutter_app/services/sensor_service.dart';
import 'package:flutter_app/services/theme_controller.dart';

Future<void> main() async {
  WidgetsFlutterBinding.ensureInitialized();
  final themeController = ThemeController();
  await themeController.load();
  runApp(FederativeHarApp(themeController: themeController));
}

class FederativeHarApp extends StatelessWidget {
  final ThemeController themeController;

  const FederativeHarApp({super.key, required this.themeController});

  static ThemeData _buildTheme(Brightness brightness) => ThemeData(
        useMaterial3: true,
        colorScheme: ColorScheme.fromSeed(
          seedColor: Colors.teal,
          brightness: brightness,
        ),
      );

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: themeController,
      builder: (context, _) => MaterialApp(
        title: 'Federative HAR',
        debugShowCheckedModeBanner: false,
        theme: _buildTheme(Brightness.light),
        darkTheme: _buildTheme(Brightness.dark),
        themeMode: themeController.mode,
        home: HomeShell(themeController: themeController),
      ),
    );
  }
}

class HomeShell extends StatefulWidget {
  final ThemeController themeController;

  const HomeShell({super.key, required this.themeController});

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
  late final SensorService _sensorService;

  bool _initialized = false;
  String? _initError;

  @override
  void initState() {
    super.initState();
    _logger = CommLogger();
    _bootstrap();
  }

  Future<void> _bootstrap() async {
    try {
      _bridge = NativeHarBridge();
      _modelManager = ModelManager(bridge: _bridge, logger: _logger);
      _datasetManager = DatasetManager(logger: _logger);
      _apiClient = FlApiClient(modelManager: _modelManager, logger: _logger);
      _sensorService = SensorService(
        bridge: _bridge,
        modelManager: _modelManager,
        logger: _logger,
      );

      await _modelManager.init();
      await _datasetManager.init();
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
      return const Scaffold(
        body: Center(child: CircularProgressIndicator()),
      );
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
        modelManager: _modelManager,
        datasetManager: _datasetManager,
        sensorService: _sensorService,
        apiClient: _apiClient,
        logger: _logger,
      ),
      LogsServerScreen(
        modelManager: _modelManager,
        apiClient: _apiClient,
        logger: _logger,
        themeController: widget.themeController,
      ),
    ];

    return Scaffold(
      appBar: AppBar(
        title: const Text('Federative HAR'),
      ),
      body: IndexedStack(
        index: _selectedIndex,
        children: screens,
      ),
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
            label: 'Train MVP',
          ),
          NavigationDestination(
            icon: Icon(Icons.terminal_outlined),
            selectedIcon: Icon(Icons.terminal),
            label: 'Logs & Server',
          ),
        ],
      ),
    );
  }
}
