import hashlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

import ollama_service as client

loader = importlib.machinery.SourceFileLoader('root_helper', str(client.SOURCE))
spec = importlib.util.spec_from_loader(loader.name, loader)
root = importlib.util.module_from_spec(spec)
loader.exec_module(root)


class LifecycleTests(unittest.TestCase):
    def test_cpu_and_policy(self):
        self.assertEqual(client.desired_cpus('auto', set(range(24))), set(range(24)) - {1})
        self.assertEqual(client.desired_cpus('auto', {0}), {0})
        self.assertIsNone(client.desired_cpus('none', {0, 1}))
        with self.assertRaises(ValueError):
            client.desired_cpus('3', {0, 1})
        self.assertEqual(client.desired_cpus('0,2', {0, 1, 2}), {0, 2})
        self.assertEqual(client.policy_text('liaolin'), root.policy_text('liaolin'))
        with self.assertRaises(ValueError):
            client.policy_text('user ALL=(ALL) ALL')
        self.assertNotIn('systemctl', client.policy_text('liaolin'))

    def test_sudo_ignores_cached_credentials(self):
        with tempfile.TemporaryDirectory() as directory:
            helper = Path(directory) / 'helper'
            helper.write_text('example')
            with mock.patch.object(client, 'HELPER', helper), \
                 mock.patch.object(Path, 'stat') as stat, \
                 mock.patch.object(client, 'command', return_value='{"pid": 12}') as command:
                stat.return_value.st_uid = 0
                stat.return_value.st_mode = 0o100755
                self.assertEqual(client.helper(['status'])['pid'], 12)
                self.assertEqual(command.call_args.args[0][:4], ['sudo', '-n', '-k', '--'])

    def test_first_setup_and_repeat_do_not_reinstall(self):
        state = {'setting': 'auto', 'effective_cpus': [0, 2], 'threads': {'10': '0,2'},
                 'active_clients': False, 'models': []}
        with tempfile.TemporaryDirectory() as directory:
            missing = Path(directory) / 'missing'
            with mock.patch.object(client, 'HELPER', missing), mock.patch.object(client.os, 'geteuid', return_value=1000), \
                 mock.patch.object(client.os, 'getuid', return_value=1000), \
                 mock.patch.object(client.pwd, 'getpwuid', return_value=mock.Mock(pw_name='liaolin')), \
                 mock.patch.object(client.sys.stdin, 'isatty', return_value=True), \
                 mock.patch('builtins.input', return_value='INSTALL'), \
                 mock.patch.object(client.subprocess, 'run') as install, \
                 mock.patch.object(client, 'helper', return_value=state), \
                 mock.patch.object(client, 'verify_affinity'):
                self.assertEqual(client.ensure_initialized('auto', True), state)
                self.assertEqual(install.call_count, 1)
                self.assertEqual(install.call_args.args[0][0], 'sudo')
            installed = Path(directory) / 'installed'
            installed.write_bytes(client.SOURCE.read_bytes())
            with mock.patch.object(client, 'HELPER', installed), mock.patch.object(client.os, 'geteuid', return_value=1000), \
                 mock.patch.object(Path, 'stat') as stat, mock.patch.object(client, 'helper', return_value=state), \
                 mock.patch.object(client, 'verify_affinity'), mock.patch.object(client.subprocess, 'run') as install:
                stat.return_value.st_uid = 0
                stat.return_value.st_mode = 0o100755
                self.assertEqual(client.ensure_initialized('auto', True), state)
                install.assert_not_called()

    def test_no_permission_or_no_confirmation_stops(self):
        with mock.patch.object(client.os, 'geteuid', return_value=1000):
            with self.assertRaisesRegex(RuntimeError, 'confirm-exclusive'):
                client.ensure_initialized('auto', False)
        with mock.patch.object(client.os, 'geteuid', return_value=1000), \
             mock.patch.object(client, 'HELPER', Path('/nonexistent/rethinknav-helper')):
            with self.assertRaisesRegex(RuntimeError, 'missing'):
                client.ensure_initialized('auto', True, initialize=False)
        with mock.patch.object(client, 'helper', side_effect=subprocess.CalledProcessError(1, 'sudo', stderr='sudo: password required')):
            with self.assertRaises(subprocess.CalledProcessError):
                client.cycle('auto', True, lambda *a: None)

    def test_affinity_mismatch_and_other_clients(self):
        with mock.patch.object(client, 'desired_cpus', return_value={0, 2}):
            with self.assertRaisesRegex(RuntimeError, 'affinity'):
                client.verify_affinity('auto', {'setting': 'auto', 'effective_cpus': [0, 1, 2],
                                               'threads': {'1': '0,2'}})
            with self.assertRaisesRegex(RuntimeError, 'thread affinity'):
                client.verify_affinity('auto', {'setting': 'auto', 'effective_cpus': [0, 2],
                                               'threads': {'1': '0-2'}})
        with mock.patch.object(root, 'identity', return_value=(10, 'group')), \
             mock.patch.object(root, 'cmd', return_value='ESTAB'):
            with self.assertRaisesRegex(RuntimeError, 'active clients'):
                root.exclusive()

    def test_cycle_failure_and_timeout(self):
        with mock.patch.object(root, 'exclusive', return_value=(10, 'group')), \
             mock.patch.object(root, 'status', return_value={'pid': 10}), \
             mock.patch.object(root, 'unload') as unload, \
             mock.patch.object(root, 'restart', side_effect=RuntimeError('restart failed')):
            with self.assertRaisesRegex(RuntimeError, 'restart failed'):
                root.cycle(True)
            unload.assert_called_once()
            self.assertEqual(root.cycle(False)['after']['pid'], 10)
        with mock.patch.object(root, 'cmd'), \
             mock.patch.object(root, 'status', side_effect=RuntimeError('offline')), \
             mock.patch.object(root.time, 'monotonic', side_effect=[0, 0, 46]), \
             mock.patch.object(root.time, 'sleep'):
            with self.assertRaisesRegex(RuntimeError, 'health check timed out'):
                root.restart(10)

    def test_root_setup_and_repeat(self):
        with tempfile.TemporaryDirectory() as directory:
            drop = Path(directory) / 'unit/affinity.conf'
            policies = Path(directory) / 'sudoers'
            with mock.patch.object(root, 'DROP', drop), mock.patch.object(root, 'POLICIES', policies), \
                 mock.patch.object(root, 'policy_text', return_value='policy\n'), \
                 mock.patch.object(root, 'wanted', return_value={0, 2}), \
                 mock.patch.object(root, 'exclusive', return_value=(10, 'group')), \
                 mock.patch.object(root, 'cmd', return_value=''), \
                 mock.patch.object(root, 'managed'), mock.patch.object(root, 'unload'), \
                 mock.patch.object(root, 'restart') as restart, mock.patch.object(root, 'status'):
                root.setup('liaolin', 'auto')
                self.assertIn('AllowedCPUs=0,2', drop.read_text())
                self.assertEqual((policies / 'rethinknav-ollama-liaolin').read_text(), 'policy\n')
                root.setup('liaolin', 'auto')
                restart.assert_called_once_with(10)
                root.setup('liaolin', 'none', remove=True)
                self.assertFalse(drop.exists())
                self.assertFalse((policies / 'rethinknav-ollama-liaolin').exists())

    def test_kernel_alert_and_provenance(self):
        import batch_eval as batch
        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(batch.KernelWatch, 'read', side_effect=[('', 'a'), ('NVRM: Xid 16', 'b')]):
            watch = batch.KernelWatch(Path(directory))
            with self.assertRaisesRegex(RuntimeError, 'New kernel'):
                watch.check()
            self.assertIn('Xid', (Path(directory) / 'kernel_alerts.log').read_text())
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(ValueError, 'provenance'):
                batch.check_scheduler_provenance(Path(directory), {'7': {}}, 'new')

    def test_repeated_cleanup(self):
        import batch_eval as batch
        child = mock.Mock(pid=123)
        with mock.patch.object(batch, 'group_members', side_effect=[[(123, 'S')], [], []]), \
             mock.patch.object(batch.os, 'killpg') as kill, mock.patch.object(batch.signal, 'signal'):
            batch.stop_group(child, 1)
            batch.stop_group(child, 1)
            kill.assert_called_once_with(123, batch.signal.SIGTERM)

    def test_initialize_only_never_starts_evaluation(self):
        import batch_eval as batch
        with mock.patch.object(batch.sys, 'argv', ['batch', '--initialize-only', '--confirm-exclusive-ollama']), \
             mock.patch.object(batch.service, 'ensure_initialized') as initialize, mock.patch.object(batch, 'run') as run:
            batch.main()
            initialize.assert_called_once_with('auto', True, True)
            run.assert_not_called()


if __name__ == '__main__':
    unittest.main()
