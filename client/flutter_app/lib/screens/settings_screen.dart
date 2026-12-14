import 'package:material_ui/material_ui.dart';
import 'package:flutter/services.dart';

import 'package:flutter_app/screens/training_report_actions.dart';
import 'package:flutter_app/services/app_version.dart';
import 'package:flutter_app/services/comm_logger.dart';
import 'package:flutter_app/services/fl_api_client.dart';
import 'package:flutter_app/services/model_manager.dart';
import 'package:flutter_app/services/round_status_tracker.dart';
import 'package:flutter_app/services/seasonal_controller.dart';
import 'package:flutter_app/services/theme_controller.dart';
import 'package:flutter_app/services/training_report.dart';

class SettingsScreen extends StatefulWidget {
  final ModelManager modelManager;
  final FlApiClient apiClient;
  final CommLogger logger;
  final ThemeController themeController;
  final SeasonalController seasonalController;
  final AppVersion appVersion;
  final RoundStatusTracker roundTracker;
  final TrainingReportStore reportStore;

  const SettingsScreen({
    super.key,
    required this.modelManager,
    required this.apiClient,
    required this.logger,
    required this.themeController,
    required this.seasonalController,
    required this.appVersion,
    required this.roundTracker,
    required this.reportStore,
  });

  @override
  State<SettingsScreen> createState() => _SettingsScreenState();
}

class _SettingsScreenState extends State<SettingsScreen> {
  late final TextEditingController _urlController;
  bool _isConnecting = false;

  @override
  void initState() {
    super.initState();
    _urlController = TextEditingController(text: widget.modelManager.serverUrl);
  }

  @override
  void dispose() {
    _urlController.dispose();
    super.dispose();
  }

  Future<void> _connectAndSync() async {
    if (_isConnecting) return;
    setState(() => _isConnecting = true);
    final ok = await widget.apiClient.checkHealthAndSync(_urlController.text);
    if (ok) await widget.roundTracker.refresh();
    if (mounted) {
      setState(() => _isConnecting = false);
    }
  }

  Future<void> _copyLogs() async {
    final text = widget.logger.copyAll();
    await Clipboard.setData(ClipboardData(text: text));
    if (!mounted) return;
    ScaffoldMessenger.of(context).showSnackBar(
      const SnackBar(
        content: Text('Copied logs to clipboard'),
        duration: Duration(seconds: 2),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    return Padding(
      padding: const EdgeInsets.all(16),
      child: Column(
        crossAxisAlignment: CrossAxisAlignment.stretch,
        children: [
          Card(
            elevation: 0,
            color: theme.colorScheme.surfaceContainerHighest.withAlpha(110),
            child: Padding(
              padding: const EdgeInsets.all(14),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.start,
                children: [
                  TextField(
                    controller: _urlController,
                    keyboardType: TextInputType.url,
                    decoration: const InputDecoration(
                      labelText: 'Server URL',
                      hintText: 'http://192.168.1.100:8000',
                      prefixIcon: Icon(Icons.dns),
                      border: OutlineInputBorder(),
                      isDense: true,
                    ),
                  ),
                  const SizedBox(height: 10),
                  ListenableBuilder(
                    listenable: widget.modelManager,
                    builder: (context, _) {
                      return Row(
                        children: [
                          Icon(
                            Icons.fingerprint,
                            size: 16,
                            color: theme.colorScheme.onSurfaceVariant,
                          ),
                          const SizedBox(width: 6),
                          Expanded(
                            child: Text(
                              'Client ID: ${widget.modelManager.clientId}',
                              style: theme.textTheme.bodySmall?.copyWith(
                                fontFamily: 'monospace',
                              ),
                            ),
                          ),
                          Text(
                            widget.modelManager.displayLabel,
                            style: theme.textTheme.labelMedium?.copyWith(
                              color: theme.colorScheme.primary,
                              fontWeight: FontWeight.w600,
                            ),
                          ),
                        ],
                      );
                    },
                  ),
                  ListenableBuilder(
                    listenable: Listenable.merge([
                      widget.roundTracker,
                      widget.modelManager,
                    ]),
                    builder: (context, _) {
                      final status = widget.roundTracker.status;
                      if (status == null) return const SizedBox.shrink();
                      final awaiting = widget.modelManager.isAwaitingRound;
                      return Padding(
                        padding: const EdgeInsets.only(top: 6),
                        child: Row(
                          children: [
                            Icon(
                              awaiting
                                  ? Icons.hourglass_top
                                  : Icons.groups_outlined,
                              size: 16,
                              color: theme.colorScheme.onSurfaceVariant,
                            ),
                            const SizedBox(width: 6),
                            Expanded(
                              child: Text(
                                'Round v${status.targetVersion}: '
                                '${status.acceptedClients}/${status.minClients} '
                                '• ${status.secondsRemaining.ceil()}s'
                                '${awaiting ? ' • submitted' : ''}',
                                overflow: TextOverflow.ellipsis,
                                style: theme.textTheme.bodySmall?.copyWith(
                                  fontFeatures: const [
                                    FontFeature.tabularFigures(),
                                  ],
                                ),
                              ),
                            ),
                          ],
                        ),
                      );
                    },
                  ),
                  const SizedBox(height: 12),
                  SizedBox(
                    width: double.infinity,
                    child: FilledButton.icon(
                      onPressed: _isConnecting ? null : _connectAndSync,
                      icon: _isConnecting
                          ? const SizedBox(
                              width: 18,
                              height: 18,
                              child: CircularProgressIndicator(strokeWidth: 2),
                            )
                          : const Icon(Icons.cloud_sync),
                      label: Text(
                        _isConnecting ? 'Syncing...' : 'Connect & Sync',
                      ),
                    ),
                  ),
                ],
              ),
            ),
          ),
          const SizedBox(height: 12),
          Row(
            children: [
              Icon(
                Icons.palette_outlined,
                size: 18,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: 8),
              Text('Theme', style: theme.textTheme.titleSmall),
              const SizedBox(width: 12),
              Expanded(
                child: ListenableBuilder(
                  listenable: widget.themeController,
                  builder: (context, _) => SegmentedButton<ThemeMode>(
                    segments: const [
                      ButtonSegment(
                        value: ThemeMode.system,
                        label: Text('System'),
                      ),
                      ButtonSegment(
                        value: ThemeMode.light,
                        label: Text('Light'),
                      ),
                      ButtonSegment(value: ThemeMode.dark, label: Text('Dark')),
                    ],
                    selected: {widget.themeController.mode},
                    showSelectedIcon: false,
                    style: const ButtonStyle(
                      visualDensity: VisualDensity.compact,
                    ),
                    onSelectionChanged: (s) =>
                        widget.themeController.setMode(s.first),
                  ),
                ),
              ),
            ],
          ),
          if (widget.seasonalController.isSnowSeasonActive)
            ListenableBuilder(
              listenable: widget.seasonalController,
              builder: (context, _) => SwitchListTile(
                contentPadding: EdgeInsets.zero,
                dense: true,
                secondary: const Icon(Icons.ac_unit),
                title: const Text('Seasonal Snowfall'),
                subtitle: const Text('Winter overlay (Dec 10 – Jan 10)'),
                value: widget.seasonalController.snowEnabled,
                onChanged: widget.seasonalController.setSnowEnabled,
              ),
            ),
          const SizedBox(height: 12),
          Row(
            children: [
              Icon(
                Icons.analytics_outlined,
                size: 18,
                color: theme.colorScheme.onSurfaceVariant,
              ),
              const SizedBox(width: 8),
              Text('Last training report', style: theme.textTheme.titleSmall),
            ],
          ),
          const SizedBox(height: 4),
          TrainingReportActions(store: widget.reportStore),
          const SizedBox(height: 8),
          Row(
            children: [
              Text(
                'Communication Log Console',
                style: theme.textTheme.titleSmall,
              ),
              const Spacer(),
              TextButton.icon(
                onPressed: _copyLogs,
                icon: const Icon(Icons.copy, size: 16),
                label: const Text('Copy'),
              ),
              TextButton.icon(
                onPressed: widget.logger.clear,
                icon: const Icon(Icons.delete_outline, size: 16),
                label: const Text('Clear'),
              ),
            ],
          ),
          const SizedBox(height: 4),
          Expanded(
            child: Container(
              width: double.infinity,
              padding: const EdgeInsets.all(12),
              decoration: BoxDecoration(
                color: const Color(0xFF121417),
                borderRadius: BorderRadius.circular(12),
              ),
              child: ListenableBuilder(
                listenable: widget.logger,
                builder: (context, _) {
                  final entries = widget.logger.entries;
                  if (entries.isEmpty) {
                    return const Text(
                      'No log entries yet.',
                      style: TextStyle(
                        color: Colors.white54,
                        fontFamily: 'monospace',
                        fontSize: 12,
                      ),
                    );
                  }
                  return ListView.builder(
                    reverse: true,
                    itemCount: entries.length,
                    itemBuilder: (context, index) {
                      final entry = entries[entries.length - 1 - index];
                      return Padding(
                        padding: const EdgeInsets.symmetric(vertical: 2),
                        child: SelectableText(
                          entry,
                          style: const TextStyle(
                            color: Color(0xFFD6E3DF),
                            fontFamily: 'monospace',
                            fontSize: 12,
                            height: 1.35,
                          ),
                        ),
                      );
                    },
                  );
                },
              ),
            ),
          ),
          const SizedBox(height: 8),
          Text(
            widget.appVersion.label,
            textAlign: TextAlign.center,
            style: theme.textTheme.labelSmall?.copyWith(
              color: theme.colorScheme.onSurfaceVariant,
            ),
          ),
        ],
      ),
    );
  }
}
