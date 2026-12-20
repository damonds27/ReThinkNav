"""Exercise run attribution, attempts, and missing data without Habitat."""
import csv
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

path = Path(__file__).resolve().parents[1] / 'vlnce_baselines/common/analysis/episode_stats.py'
spec = importlib.util.spec_from_file_location('episode_stats', path)
stats = importlib.util.module_from_spec(spec)
spec.loader.exec_module(stats)


class EpisodeStatsTest(unittest.TestCase):
    def test_event_counts_and_multiple_attempts(self):
        with tempfile.TemporaryDirectory() as directory:
            log = Path(directory) / 'nav.log'
            log.write_text('''2026 | The current episode id is 7
2026 | ----- Step 0 -----
2026 | ===== Detect Loop =====
2026 | loop_flags: True
2026 | Invalid prediction. Valid options: {1}
2026 | Viewpoint prediction attempt 2: response
2026 | Completion reformat: {}
2026 | The current episode id is 7
2026 | ----- Step 1 -----
2026 | The current episode id is 7
2026 | ----- Step 0 -----
''')
            attempts = stats.parse_nav([log])['7']
            self.assertEqual(len(attempts), 2)
            self.assertEqual(attempts[0]['steps'], [0, 1])
            for field in ('loop_checks', 'loop_triggers', 'invalid_predictions', 'prediction_retries', 'completion_reformats'):
                self.assertEqual(attempts[0][field], 1)

    def test_think_run_coverage_and_limit(self):
        root = Path(__file__).resolve().parents[1] / 'logs'
        run = root / 'experiment_artifacts/VL-think-batch-100/20261218_162117_459222'
        if not run.exists():
            self.skipTest('Historical data unavailable')
        rows, summary = stats.summarize('VL-think-batch-100', run, root)
        self.assertEqual(summary['completed_in_this_run'], 100)
        self.assertFalse(summary['duplicate_csv_steps'])
        self.assertFalse(summary['incomplete_or_ambiguous'])
        self.assertEqual(sum(row['reached_maximum_steps'] for row in rows), 13)
        episode7 = next(row for row in rows if row['episode_id'] == '7')
        self.assertEqual(episode7['step_rows'], 7)
        self.assertEqual(episode7['loop_checks'], 6)


if __name__ == '__main__':
    unittest.main()
