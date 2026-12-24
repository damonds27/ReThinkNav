import importlib.util
import itertools
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('batch_eval', ROOT / 'batch_eval.py')
batch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(batch)

METRICS = dict(steps_taken=1, distance_to_goal=1, success=1, oracle_success=1,
               path_length=1, collisions=0, spl=1, ndtw=1)


def line(episode):
    return (json.dumps({'episode_id': episode, 'metrics': METRICS}) + '\n').encode()


class BatchTests(unittest.TestCase):
    def setUp(self):
        previous_directory = os.getcwd()
        self.addCleanup(os.chdir, previous_directory)
        patches = [
            mock.patch.object(batch, 'source_fingerprint', return_value='test-source'),
            mock.patch.object(batch, 'check_scheduler_provenance'),
            mock.patch.object(batch.service, 'ensure_initialized'),
            mock.patch.object(batch.service, 'verify_affinity', return_value={}),
            mock.patch.object(batch.service, 'verify_ready'),
            mock.patch.object(batch, 'KernelWatch'),
            mock.patch.object(batch, 'process_identity', return_value=('S', 123456, 123456, 1)),
            mock.patch.object(batch, 'group_members', return_value=[]),
        ]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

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
                manifest_dir = root / 'logs/experiment_artifacts' / batch.EXPERIMENT / 'previous'
                manifest_dir.mkdir(parents=True)
                (manifest_dir / 'run_manifest.json').write_text(json.dumps({'model': {'requested': batch.MODEL, 'thinking_enabled_requested': False}, 'navigation': {'mode': 'baseline'}, 'fallback': {'enabled': False}}))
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
                           mock.patch.object(batch, 'between_batches')]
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

    def test_baseline_thinking_commands_and_legacy_defaults(self):
        for mode in ('baseline',):
            for thinking in (False, True):
                cmd = batch.command('python', ['7', '11'], 'fresh-experiment', mode, thinking)
                self.assertEqual(cmd[cmd.index('--exp_name') + 1], 'fresh-experiment')
                self.assertEqual('--thinking' in cmd, thinking)
                self.assertNotIn('--navigation-mode', cmd)
                self.assertNotIn('--timeout-fallback', cmd)
        legacy = batch.command('python', ['7'])
        self.assertEqual(legacy[legacy.index('--exp_name') + 1], batch.EXPERIMENT)
        self.assertNotIn('--thinking', legacy)
        self.assertNotIn('--navigation-mode', legacy)

    def test_configuration_validation_and_new_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = root / 'results.jsonl'
            self.assertEqual(batch.read_results(result, ['7']), (b'', {}))
            with mock.patch.object(batch, 'ROOT', root):
                batch.validate_experiment('new', 'baseline', True, result)
                result.write_bytes(line('7'))
                with self.assertRaisesRegex(ValueError, 'no run manifest'):
                    batch.validate_experiment('new', 'baseline', True, result)
                directory = root / 'logs/experiment_artifacts/new/first'
                directory.mkdir(parents=True)
                manifest = directory / 'run_manifest.json'
                data = {'model': {'requested': batch.MODEL, 'thinking_enabled_requested': True},
                        'navigation': {'mode': 'baseline'}, 'fallback': {'enabled': False}}
                manifest.write_text(json.dumps(data))
                batch.validate_experiment('new', 'baseline', True, result)
                for mode, thinking in [('joint', True), ('baseline', False)]:
                    with self.assertRaisesRegex(ValueError, 'mismatch'):
                        batch.validate_experiment('new', mode, thinking, result)
                data['model']['requested'] = 'different-model'
                manifest.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, 'mismatch'):
                    batch.validate_experiment('new', 'baseline', True, result)

    def test_new_experiment_starts_and_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = root / 'logs/eval_results/new/realtime_stats_rank0.jsonl'
            calls = []
            class FakeProcess:
                pid = 123456
                returncode = 0
                def __init__(self, cmd, **kwargs):
                    ids = cmd[cmd.index('--resume-episode-ids') + 1].split(',')
                    calls.append(ids)
                    manifest = root / 'logs/experiment_artifacts/new/run1/run_manifest.json'
                    manifest.parent.mkdir(parents=True, exist_ok=True)
                    manifest.write_text(json.dumps({'model': {'requested': batch.MODEL, 'thinking_enabled_requested': True},
                                                    'navigation': {'mode': 'baseline'}, 'fallback': {'enabled': False}}))
                    with result.open('ab') as stream:
                        for episode in ids:
                            stream.write(line(episode))
                def poll(self):
                    return 0
            args = type('Args', (), {'batch_size': 2, 'rest_seconds': 0, 'python': 'fake',
                                     'skip_episode_ids': '', 'experiment': 'new',
                                     'navigation_mode': 'baseline', 'thinking': True})()
            with mock.patch.object(batch, 'ROOT', root), mock.patch.object(batch, 'ordered_targets', return_value=['1', '2', '3']), \
                 mock.patch.object(batch, 'monitor', return_value=None), mock.patch.object(batch.subprocess, 'Popen', FakeProcess), \
                 mock.patch.object(batch.os, 'killpg', side_effect=ProcessLookupError), mock.patch.object(batch, 'between_batches'):
                batch.run(args)
                self.assertEqual(calls, [['1', '2'], ['3']])
                before = result.read_bytes()
                batch.run(args)
                self.assertEqual(calls, [['1', '2'], ['3']])
                self.assertEqual(result.read_bytes(), before)

    def test_unload_failure_stops_next_batch(self):
        args = type('Args', (), {'ollama_cpus': 'auto', 'restart_ollama': True})()
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(batch.service, 'cycle', side_effect=OSError('offline')):
            with self.assertRaisesRegex(OSError, 'offline'):
                batch.between_batches(args, Path(directory))

    def test_timeout_deferral_and_single_batch_limit(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = root / 'logs/eval_results/new/realtime_stats_rank0.jsonl'
            calls = []
            class FakeProcess:
                pid = 123456
                returncode = 0
                def __init__(self, cmd, **kwargs):
                    ids = cmd[cmd.index('--resume-episode-ids') + 1].split(',')
                    calls.append(ids)
                    with result.open('ab') as stream:
                        for ep in ids:
                            if ep != '2':
                                stream.write(line(ep))
                    if '2' in ids:
                        with (result.parent / 'api_failures_rank0.jsonl').open('a') as stream:
                            stream.write(json.dumps({'episode_id': '2', 'error_type': 'APITimeoutError'}) + '\n')
                def poll(self):
                    return 0
            args = type('Args', (), {'batch_size': 2, 'rest_seconds': 0, 'python': 'fake',
                                     'skip_episode_ids': '', 'experiment': 'new',
                                     'navigation_mode': 'baseline', 'thinking': True, 'max_batches': 1})()
            with mock.patch.object(batch, 'ROOT', root), mock.patch.object(batch, 'ordered_targets', return_value=['1', '2', '3']), \
                 mock.patch.object(batch, 'monitor'), mock.patch.object(batch.subprocess, 'Popen', FakeProcess), \
                 mock.patch.object(batch, 'between_batches') as unload:
                batch.run(args)
                self.assertEqual(calls, [['1', '2']])
                unload.assert_not_called()
                self.assertEqual(set(batch.read_results(result, ['1', '2', '3'])[1]), {'1'})
                self.assertEqual(batch.new_timeout_ids(result.parent / 'api_failures_rank0.jsonl', b''), {'2'})

    def test_selected_subset_resume_and_timeout(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = root / 'logs/eval_results/new/realtime_stats_rank0.jsonl'
            result.parent.mkdir(parents=True)
            result.write_bytes(line('3'))
            calls = []
            class FakeProcess:
                pid = 123456
                returncode = 0
                def __init__(self, cmd, **kwargs):
                    ids = cmd[cmd.index('--resume-episode-ids') + 1].split(',')
                    calls.append(ids)
                    with result.open('ab') as stream:
                        for episode in ids:
                            if episode != '2':
                                stream.write(line(episode))
                    if '2' in ids:
                        with (result.parent / 'api_failures_rank0.jsonl').open('a') as stream:
                            stream.write(json.dumps({'episode_id': '2', 'error_type': 'APITimeoutError'}) + '\n')
                def poll(self):
                    return 0
            args = type('Args', (), {'batch_size': 1, 'rest_seconds': 0, 'python': 'fake',
                                     'skip_episode_ids': None, 'episode_ids': '4,2,3',
                                     'experiment': 'new', 'navigation_mode': 'baseline',
                                     'thinking': True})()
            original = result.read_bytes()
            with mock.patch.object(batch, 'ROOT', root), \
                 mock.patch.object(batch, 'ordered_targets', return_value=['1', '2', '3', '4']), \
                 mock.patch.object(batch, 'validate_experiment'), mock.patch.object(batch, 'monitor'), \
                 mock.patch.object(batch.subprocess, 'Popen', FakeProcess), \
                 mock.patch.object(batch, 'between_batches') as recycle:
                batch.run(args)
                self.assertEqual(calls, [['2'], ['4']])
                recycle.assert_called_once()
                self.assertTrue(result.read_bytes().startswith(original))
                self.assertEqual(set(batch.read_results(result, ['1', '2', '3', '4'])[1]), {'3', '4'})
                manifest = next((root / 'logs/batch_scheduler').rglob('scheduler_manifest.json'))
                self.assertEqual(json.loads(manifest.read_text())['selected_episode_ids'], ['2', '3', '4'])

    def test_selected_ids_validation_and_explicit_skip(self):
        args = type('Args', (), {'skip_episode_ids': '', 'episode_ids': '2,2'})()
        with mock.patch.object(batch, 'ordered_targets', return_value=['1', '2']):
            for value in ('2,2', '3', ''):
                args.episode_ids = value
                with self.assertRaises(ValueError):
                    batch.run(args)

    def test_full_target_timeout_deferral_then_resume_includes_810(self):
        order = batch.ordered_targets()
        self.assertEqual(len(order), 100)
        self.assertIn('810', order)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            result = root / 'logs/eval_results/fresh-think/realtime_stats_rank0.jsonl'
            calls = []
            timeout_enabled = True

            class FakeProcess:
                pid = 123456
                returncode = 0

                def __init__(self, cmd, **kwargs):
                    ids = cmd[cmd.index('--resume-episode-ids') + 1].split(',')
                    calls.append(ids)
                    if '--thinking' not in cmd or '--timeout-fallback' in cmd:
                        raise AssertionError('Unexpected inference configuration')
                    if kwargs['env']['VLN_REQUEST_TIMEOUT_SECONDS'] != '180':
                        raise AssertionError('Worker timeout was not inherited')
                    manifest = root / 'logs/experiment_artifacts/fresh-think/worker/run_manifest.json'
                    manifest.parent.mkdir(parents=True, exist_ok=True)
                    manifest.write_text(json.dumps({
                        'model': {'requested': batch.MODEL, 'thinking_enabled_requested': True},
                        'fallback': {'enabled': False},
                    }))
                    with result.open('ab') as stream:
                        for episode in ids:
                            if timeout_enabled and episode == '810':
                                with (result.parent / 'api_failures_rank0.jsonl').open('a') as failures:
                                    failures.write(json.dumps({
                                        'episode_id': episode, 'error_type': 'APITimeoutError',
                                    }) + '\n')
                            else:
                                stream.write(line(episode))

                def poll(self):
                    return 0

            args = type('Args', (), {
                'batch_size': 5, 'rest_seconds': 100, 'python': 'fake',
                'skip_episode_ids': None, 'experiment': 'fresh-think',
                'navigation_mode': 'baseline', 'thinking': True,
            })()
            clock = itertools.count(step=1000)
            with mock.patch.object(batch, 'ROOT', root), \
                 mock.patch.object(batch, 'ordered_targets', return_value=order), \
                 mock.patch.object(batch, 'monitor'), \
                 mock.patch.object(batch.subprocess, 'Popen', FakeProcess), \
                 mock.patch.object(batch, 'between_batches') as recycle, \
                 mock.patch.object(batch.time, 'monotonic', side_effect=lambda: next(clock)), \
                 mock.patch.dict(os.environ, {'VLN_REQUEST_TIMEOUT_SECONDS': '180'}):
                batch.run(args)
                self.assertEqual([episode for ids in calls for episode in ids], order)
                self.assertEqual(len(calls), 20)
                self.assertEqual(recycle.call_count, 19)
                before = result.read_bytes()
                self.assertEqual(set(batch.read_results(result, order)[1]), set(order) - {'810'})
                deferred = next((root / 'logs/batch_scheduler').rglob('deferred_timeouts.jsonl'))
                self.assertEqual(json.loads(deferred.read_text())['episode_ids'], ['810'])
                scheduler = next((root / 'logs/batch_scheduler').rglob('scheduler_manifest.json'))
                self.assertEqual(json.loads(scheduler.read_text())['skip_episode_ids'], [])
                timeout_enabled = False
                calls.clear()
                batch.run(args)
                self.assertEqual(calls, [['810']])
                self.assertEqual(len(batch.read_results(result, order)[1]), 100)
                self.assertTrue(result.read_bytes().startswith(before))

    def test_stale_or_non_timeout_failures_cannot_explain_missing_results(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            failure = root / 'failures.jsonl'
            previous = (json.dumps({'episode_id': '7', 'error_type': 'APITimeoutError'}) + '\n').encode()
            failure.write_bytes(previous)
            self.assertEqual(batch.new_timeout_ids(failure, previous), set())
            failure.write_bytes(previous + (json.dumps({
                'episode_id': '7', 'error_type': 'APIConnectionError',
            }) + '\n').encode())
            self.assertEqual(batch.new_timeout_ids(failure, previous), set())
            results = root / 'results.jsonl'
            with self.assertRaisesRegex(ValueError, 'missing'):
                batch.verify_batch(results, ['7'], b'', {}, ['7'])

    def test_joint_mode_is_rejected_before_worker_start(self):
        with self.assertRaisesRegex(ValueError, 'baseline navigation only'):
            batch.command('python', ['7'], 'fresh', 'joint', True)


if __name__ == '__main__':
    unittest.main()
