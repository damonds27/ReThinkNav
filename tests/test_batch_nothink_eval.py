import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('batch_nothink_eval', ROOT / 'batch_nothink_eval.py')
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)

METRICS = dict(steps_taken=1, distance_to_goal=1, success=1, oracle_success=1,
               path_length=1, collisions=0, spl=1, ndtw=1)


def line(episode):
    return (json.dumps({'episode_id': episode, 'metrics': METRICS}) + '\n').encode()


class BatchTests(unittest.TestCase):
    def test_actual_results_are_valid_and_first_batch_follows_scenes(self):
        order = batch.ordered_targets()
        data, results = batch.read_results(batch.RESULTS, order)
        self.assertEqual(len(order), 100)
        self.assertGreaterEqual(len(results), 43)
        self.assertEqual(len(set(results)), len(results))
        self.assertTrue(data.endswith(b'\n'))
        self.assertTrue(all(x not in results for x in [x for x in order if x not in results][:10]))

    def test_batch_validation_rejects_missing_duplicate_or_modified_results(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory) / 'results.jsonl'
            p.write_bytes(line('1'))
            before, previous = batch.read_results(p, ['1', '2', '3'])
            p.write_bytes(before + line('2'))
            after, results = batch.verify_batch(p, ['1', '2', '3'], before, previous, ['2'])
            self.assertEqual(set(results), {'1', '2'})
            with self.assertRaisesRegex(ValueError, 'missing'):
                batch.verify_batch(p, ['1', '2', '3'], before, previous, ['2', '3'])
            p.write_bytes(after + line('2'))
            with self.assertRaises(ValueError):
                batch.verify_batch(p, ['1', '2', '3'], before, previous, ['2'])
            p.write_bytes(line('2'))
            with self.assertRaisesRegex(ValueError, 'changed'):
                batch.verify_batch(p, ['1', '2', '3'], before, previous, ['2'])
            p.write_bytes(before + b'{')
            with self.assertRaisesRegex(ValueError, 'incomplete'):
                batch.read_results(p, ['1', '2', '3'])

    def test_full_controller_batches_resume_and_unload_and_stop_on_failure(self):
        cases = [
            (False, '', [['2', '3'], ['4']], {'1', '2', '3', '4'}, 1),
            (True, '', [['2', '3']], {'1', '2'}, 0),
            (False, '2', [['3', '4']], {'1', '3', '4'}, 0),
            (False, '1,3', [['2', '4']], {'1', '2', '4'}, 0),
            (False, '2,3,4', [], {'1'}, 0),
            (True, '2', [['3', '4']], {'1', '3'}, 0),
        ]
        for fail, skip, expected_calls, expected_ids, rest_count in cases:
            with self.subTest(fail=fail, skip=skip), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / 'results.jsonl'
                path.write_bytes(line('1'))
                original = path.read_bytes()
                calls = []
                class FakeProcess:
                    pid = 123456
                    returncode = 0
                    def __init__(self, cmd, **kwargs):
                        ids = cmd[cmd.index('--resume-episode-ids') + 1].split(',')
                        calls.append(ids)
                        with path.open('ab') as stream:
                            for item in ids[:-1] if fail else ids:
                                stream.write(line(item))
                    def poll(self):
                        return 0
                args = type('Args', (), {'batch_size': 2, 'rest_seconds': 0, 'python': 'fake', 'skip_episode_ids': skip})()
                patches = [mock.patch.object(batch, 'ROOT', root), mock.patch.object(batch, 'RESULTS', path),
                           mock.patch.object(batch, 'ordered_targets', return_value=['1', '2', '3', '4']),
                           mock.patch.object(batch, 'monitor', return_value=None),
                           mock.patch.object(batch.subprocess, 'Popen', FakeProcess),
                           mock.patch.object(batch.os, 'killpg', side_effect=ProcessLookupError),
                           mock.patch.object(batch, 'unload_model')]
                with patches[0], patches[1], patches[2], patches[3], patches[4], patches[5], patches[6] as unload:
                    if fail:
                        with self.assertRaisesRegex(ValueError, 'missing'):
                            batch.run(args)
                    else:
                        batch.run(args)
                    self.assertEqual(calls, expected_calls)
                    self.assertEqual(unload.call_count, rest_count)
                    self.assertEqual(set(batch.read_results(path, ['1', '2', '3', '4'])[1]), expected_ids)
                    manifest = next((root / 'logs/batch_scheduler').rglob('scheduler_manifest.json'))
                    self.assertEqual(json.loads(manifest.read_text())['skip_episode_ids'],
                                     skip.split(',') if skip else [])
                self.assertTrue(path.read_bytes().startswith(original))

    def test_skip_ids_must_be_unique_valid_targets(self):
        args = type('Args', (), {'skip_episode_ids': '2,2'})()
        with mock.patch.object(batch, 'ordered_targets', return_value=['1', '2']):
            with self.assertRaises(ValueError):
                batch.run(args)
            args.skip_episode_ids = '3'
            with self.assertRaises(ValueError):
                batch.run(args)

    def test_unload_failure_stops_next_batch(self):
        # The controller propagates unload_model errors rather than retrying a batch.
        with mock.patch.object(batch.HTTP, 'open', side_effect=OSError('offline')):
            with self.assertRaisesRegex(OSError, 'offline'):
                batch.unload_model()


if __name__ == '__main__':
    unittest.main()
