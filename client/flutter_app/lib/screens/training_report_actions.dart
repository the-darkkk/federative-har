import 'package:flutter/services.dart';
import 'package:material_ui/material_ui.dart';

import 'package:flutter_app/services/training_report.dart';

/// "Save Last Training JSON" and "Copy JSON" buttons, used on the Train and
/// Settings tabs. Disabled until a training run has produced a report.
class TrainingReportActions extends StatelessWidget {
  final TrainingReportStore store;

  const TrainingReportActions({super.key, required this.store});

  Future<void> _save(BuildContext context) async {
    final messenger = ScaffoldMessenger.of(context);
    try {
      final path = await store.saveWithDialog();
      if (path != null) {
        messenger.showSnackBar(SnackBar(content: Text('Saved $path')));
      }
    } catch (e) {
      store.logger.log('Saving the training report failed: $e');
      messenger.showSnackBar(SnackBar(content: Text('Save failed: $e')));
    }
  }

  Future<void> _copy(BuildContext context) async {
    final text = store.json;
    if (text == null) return;
    final messenger = ScaffoldMessenger.of(context);
    await Clipboard.setData(ClipboardData(text: text));
    messenger.showSnackBar(
      const SnackBar(
        content: Text('Copied training report JSON'),
        duration: Duration(seconds: 2),
      ),
    );
  }

  @override
  Widget build(BuildContext context) {
    return ListenableBuilder(
      listenable: store,
      builder: (context, _) {
        final enabled = store.hasReport;
        return Wrap(
          spacing: 8,
          runSpacing: 4,
          children: [
            OutlinedButton.icon(
              onPressed: enabled ? () => _save(context) : null,
              icon: const Icon(Icons.save_alt, size: 18),
              label: const Text('Save Last Training JSON'),
            ),
            TextButton.icon(
              onPressed: enabled ? () => _copy(context) : null,
              icon: const Icon(Icons.copy, size: 18),
              label: const Text('Copy JSON'),
            ),
          ],
        );
      },
    );
  }
}
