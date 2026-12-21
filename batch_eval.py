#!/usr/bin/env python3
"""Run one configured evaluation in separate, resumable batches."""
import argparse
import csv
import datetime as dt
import fcntl
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
import re
import ollama_service as service

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('episode_resume', ROOT / 'vlnce_baselines/common/episode_resume.py')
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)
load_episode_results = resume.load_episode_results
EXPERIMENT = 'VL-nothink-batch-100-retry'
DEFAULT_EXPERIMENT = 'VL-baseline-nothink-restart-100'
MANIFEST = ROOT / 'logs/experiment_artifacts' / EXPERIMENT / '20261219_005511_109221/run_manifest.json'
RESULTS = ROOT / 'logs/eval_results' / EXPERIMENT / 'realtime_stats_rank0.jsonl'
MODEL = 'qwen3.8:27b'


def ordered_targets(manifest_path=MANIFEST):
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    dataset = manifest['dataset']
    if (dataset['split'] != 'val_unseen' or not dataset['group_by_scene']
            or dataset['shuffle'] or dataset['max_scene_repeat_steps'] != -1
            or manifest['model']['requested'] != MODEL
            or manifest['model']['thinking_enabled_requested']
            or manifest['fallback']['enabled']):
        raise ValueError('Original manifest does not match the expected NoThink configuration')
    expected = [str(x) for x in dataset['target_episode_ids']]
    if len(expected) != 100 or len(set(expected)) != 100:
        raise ValueError('Manifest must contain exactly 100 distinct target IDs')
    path = ROOT / dataset['data_path_template'].format(split=dataset['split'])
    with gzip.open(path, 'rt', encoding='utf-8') as stream:
        episodes = json.load(stream)['episodes'][:dataset['episodes_to_load']]
    episodes.sort(key=lambda episode: episode['episode_id'])
    if [str(ep['episode_id']) for ep in episodes] != expected:
        raise ValueError('Dataset IDs or dataset ordering differ from original manifest')
    scenes = {}
    for episode in episodes:
        scenes.setdefault(episode['scene_id'], []).append(str(episode['episode_id']))
    return [episode for group in scenes.values() for episode in group]


def read_results(path, targets):
    path = Path(path)
    if not path.exists():
        return b'', {}
    if not path.is_file():
        raise ValueError('Results path is not a file: {}'.format(path))
    content = path.read_bytes()
    if content and not content.endswith(b'\n'):
        raise ValueError('Results contain an incomplete final line; inspect before resuming')
    return content, load_episode_results(str(path), targets)


def new_timeout_ids(path, before):
    """Accept only timeouts recorded by the just-finished worker, not stale failures."""
    after = path.read_bytes() if path.exists() else b''
    if not after.startswith(before):
        raise ValueError('API failure log changed unexpectedly')
    appended = after[len(before):]
    if appended and not appended.endswith(b'\n'):
        raise ValueError('Incomplete API failure record')
    failures = {}
    for line in appended.splitlines():
        if line.strip():
            event = json.loads(line)
            failures.setdefault(str(event['episode_id']), set()).add(event['error_type'])
    return {episode for episode, types in failures.items() if types == {'APITimeoutError'}}


def verify_batch(path, targets, before, previous, selected, timeout_ids=()):
    # Sync the file only after the evaluation process has exited and released its lock.
    if Path(path).exists():
        with open(path, 'rb') as stream:
            os.fsync(stream.fileno())
    after, results = read_results(path, targets)
    if not after.startswith(before):
        raise ValueError('Existing results were changed; stopping')
    new_ids = set(results) - set(previous)
    missing = set(selected) - new_ids
    unexpected = new_ids - set(selected)
    if missing - set(timeout_ids) or unexpected:
        raise ValueError('Batch results mismatch: missing={}, unexpected={}'.format(
            sorted(missing, key=int), sorted(unexpected, key=int)))
    return after, results


def sample():
    row = {'timestamp': dt.datetime.now().astimezone().isoformat(timespec='seconds')}
    temperatures = {}
    for hw in Path('/sys/class/hwmon').glob('hwmon*'):
        try:
            if (hw / 'name').read_text().strip() != 'coretemp':
                continue
            for inp in hw.glob('temp*_input'):
                label_path = inp.with_name(inp.name.replace('_input', '_label'))
                label = label_path.read_text().strip() if label_path.exists() else inp.stem
                temperatures[label] = int(inp.read_text().strip()) / 1000
        except (OSError, ValueError):
            continue
    row['cpu_temperatures_c_json'] = json.dumps(temperatures, sort_keys=True)
    memory = {}
    try:
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, value = line.split(':', 1)
            if key in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'):
                memory[key] = int(value.split()[0])
    except (OSError, ValueError, IndexError):
        pass
    for key in ('MemTotal', 'MemAvailable', 'SwapTotal', 'SwapFree'):
        row[key + '_kib'] = memory.get(key, '')
    row['load_1'], row['load_5'], row['load_15'] = os.getloadavg()
    try:
        output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,temperature.gpu,power.draw,memory.used,memory.total,utilization.gpu', '--format=csv,noheader,nounits'], text=True, stderr=subprocess.STDOUT, timeout=4)
        names = ('index', 'temperature_c', 'power_w', 'memory_used_mib', 'memory_total_mib', 'utilization_percent')
        row['gpu_readings_json'] = json.dumps([dict(zip(names, (part.strip() for part in line.split(','))))
                                              for line in output.splitlines()])
        row['gpu_error'] = ''
    except (OSError, subprocess.SubprocessError) as error:
        row['gpu_readings_json'], row['gpu_error'] = '', str(error)
    return row


def monitor(path, stop):
    fields = ['timestamp', 'cpu_temperatures_c_json', 'gpu_readings_json', 'gpu_error',
              'MemTotal_kib', 'MemAvailable_kib', 'SwapTotal_kib', 'SwapFree_kib',
              'load_1', 'load_5', 'load_15']
    with open(path, 'x', newline='', encoding='utf-8', buffering=1) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        while not stop.is_set():
            start = time.monotonic()
            writer.writerow(sample())
            stream.flush()
            stop.wait(max(0, 5 - (time.monotonic() - start)))
        os.fsync(stream.fileno())


class KernelWatch:
    """Read new kernel messages using a journal cursor for this boot."""
    severe = re.compile(r'\bOops:|\bBUG:|hard\s+LOCKUP|soft\s+lockup|'
                        r'rcu.*(?:stall|stuck)|NVRM:.*Xid|Kernel panic|'
                        r'general protection fault|invalid opcode', re.I)

    def __init__(self, directory):
        self.directory = directory
        self.cursor = self.read(['-n', '1'])[1]

    @staticmethod
    def read(args):
        output = service.command(['journalctl', '-b', '-k', '--no-pager',
                                  '-o', 'cat', '--show-cursor'] + args, timeout=10)
        match = re.search(r'^-- cursor: (.+)$', output, re.M)
        if not match:
            raise RuntimeError('Kernel journal cursor unavailable; cannot monitor safely')
        return output[:match.start()], match.group(1)

    def check(self):
        messages, cursor = self.read(['--after-cursor', self.cursor])
        self.cursor = cursor
        bad = [line for line in messages.splitlines() if self.severe.search(line)]
        if bad:
            with (self.directory / 'kernel_alerts.log').open('a', encoding='utf-8') as stream:
                stream.write(dt.datetime.now().astimezone().isoformat() + '\n')
                stream.write('\n'.join(bad) + '\n')
                stream.flush()
                os.fsync(stream.fileno())
            raise RuntimeError('New kernel or NVIDIA error; see kernel_alerts.log')


def process_identity(pid):
    try:
        stat = Path('/proc/{}/stat'.format(pid)).read_text()
        fields = stat[stat.rfind(')') + 2:].split()
        return (fields[0], int(fields[2]), int(fields[3]), int(fields[19]))
    except (FileNotFoundError, ProcessLookupError):
        return None


def group_members(pid, start):
    """Check session and start time before signaling the group created by Popen."""
    leader = process_identity(pid)
    if leader and leader[3] != start:
        raise RuntimeError('Process group leader PID was reused; refusing signal')
    members = []
    for entry in Path('/proc').iterdir():
        if not entry.name.isdigit():
            continue
        ident = process_identity(int(entry.name))
        if ident and ident[1] == pid and ident[2] == pid:
            if ident[3] < start:
                raise RuntimeError('Process group identity changed; refusing signal')
            members.append((int(entry.name), ident[0]))
    return members


def stop_group(child, start):
    # Ignore repeated interrupts while performing the bounded cleanup.
    previous = {sig: signal.signal(sig, signal.SIG_IGN)
                for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        for sig, grace in ((signal.SIGTERM, 15), (signal.SIGKILL, 5)):
            child.poll()
            members = group_members(child.pid, start)
            if not members:
                return
            try:
                os.killpg(child.pid, sig)
            except ProcessLookupError:
                return
            deadline = time.monotonic() + grace
            while time.monotonic() < deadline:
                child.poll()
                if not group_members(child.pid, start):
                    return
                time.sleep(0.2)
        raise RuntimeError('Evaluation process group remains; inspect before continuing')
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        time.sleep(1)


def command(python, selected, experiment=EXPERIMENT, navigation_mode='baseline', thinking=False):
    args = [python, '-B', 'run.py', '--exp_name', experiment, '--exp-config', 'run_ReThinkNav.yaml',
            '--llm', MODEL, '--api_key', 'not-needed', '--target_episode_ids', '0',
            '--resume-episode-ids', ','.join(selected)]
    # Preserve the original default command exactly for existing NoThink runs.
    if navigation_mode != 'baseline':
        args += ['--navigation-mode', navigation_mode]
    if thinking:
        args.append('--thinking')
    return args + ['SIMULATOR_GPU_IDS', '[0]', 'TORCH_GPU_ID', '0',
                   'TORCH_GPU_IDS', '[0]', 'EVAL.SPLIT', 'val_unseen']


def validate_experiment(experiment, navigation_mode, thinking, results_path):
    if not experiment or experiment in ('.', '..') or Path(experiment).name != experiment:
        raise ValueError('Experiment name must be one directory component')
    parent = ROOT / 'logs/experiment_artifacts' / experiment
    manifests = sorted(parent.glob('*/run_manifest.json')) if parent.is_dir() else []
    if Path(results_path).exists() and Path(results_path).stat().st_size and not manifests:
        raise ValueError('Existing results have no run manifest; configuration cannot be verified')
    for path in manifests:
        data = json.loads(path.read_text(encoding='utf-8'))
        model = data.get('model', {})
        actual = (data.get('navigation', {}).get('mode', 'baseline'),
                  model.get('thinking_enabled_requested'), model.get('requested'))
        if actual != (navigation_mode, thinking, MODEL):
            raise ValueError('Experiment configuration mismatch in {}: {}'.format(path, actual))
        if navigation_mode == 'joint' and data.get('fallback', {}).get('enabled') is not False:
            raise ValueError('Existing joint experiment fallback setting is incompatible: {}'.format(path))


def lock(path):
    handle = open(path, 'a')
    try:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        raise RuntimeError('Another process holds {}'.format(path))
    return handle


def source_fingerprint():
    paths = [ROOT / 'run.py', ROOT / 'run_ReThinkNav.yaml', ROOT / 'batch_eval.py',
             ROOT / 'ollama_service.py', ROOT / 'scripts/rethinknav-ollama', ROOT / 'habitat_extensions/task.py',
             ROOT / 'vlnce_baselines/common/base_il_trainer_llm.py']
    paths += sorted((ROOT / 'vlnce_baselines/common/navigator').glob('*.py'))
    digest = hashlib.sha256()
    for path in paths:
        digest.update(str(path.relative_to(ROOT)).encode() + b'\0')
        digest.update(path.read_bytes())
    return digest.hexdigest()


def check_scheduler_provenance(log_root, results, fingerprint):
    if not results:
        return
    manifests = list(log_root.glob('*/scheduler_manifest.json'))
    if not manifests:
        raise ValueError('Existing results lack scheduler provenance; use a new experiment name')
    for path in manifests:
        if json.loads(path.read_text()).get('source_sha256') != fingerprint:
            raise ValueError('Source version differs or is unknown in {}; use a new experiment name'.format(path))


def between_batches(args, run_dir):
    def record(phase, data):
        with (run_dir / 'ollama_lifecycle.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps({'phase': phase, **data}) + '\n')
            stream.flush()
            os.fsync(stream.fileno())
    service.cycle(args.ollama_cpus, getattr(args, 'restart_ollama', True), record)


def run(args):
    if os.geteuid() == 0:
        raise RuntimeError('Run the scheduler as a normal user')
    os.chdir(ROOT)
    order = ordered_targets()
    experiment = getattr(args, 'experiment', EXPERIMENT)
    navigation_mode = getattr(args, 'navigation_mode', 'baseline')
    thinking = getattr(args, 'thinking', False)
    results_path = RESULTS if experiment == EXPERIMENT else ROOT / 'logs/eval_results' / experiment / 'realtime_stats_rank0.jsonl'
    validate_experiment(experiment, navigation_mode, thinking, results_path)
    requested = getattr(args, 'episode_ids', None)
    selected_ids = (resume.select_episode_ids(requested, set(order))
                    if requested is not None else set(order))
    if requested is not None and not requested.strip():
        raise ValueError('episode-ids must contain at least one episode ID')
    skip_arg = args.skip_episode_ids
    if skip_arg is None:
        skip_arg = '' if requested is not None else '810'
    skipped = (resume.select_episode_ids(skip_arg, set(order)) if skip_arg else set())
    run_order = [episode for episode in order if episode in selected_ids]
    deferred = set(skipped)
    failure_path = results_path.parent / 'api_failures_rank0.jsonl'
    # Use a separate controller lock: the evaluation itself locks its results file.
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with lock(str(results_path) + '.batch-controller.lock'):
        with lock(str(results_path) + '.lock'):
            before, results = read_results(results_path, order)
        log_root = ROOT / 'logs/batch_scheduler' / experiment
        fingerprint = source_fingerprint()
        check_scheduler_provenance(log_root, results, fingerprint)
        service.ensure_initialized(getattr(args, 'ollama_cpus', 'auto'),
                                   getattr(args, 'confirm_exclusive_ollama', False),
                                   not getattr(args, 'no_initialize_ollama', False))
        log_root.mkdir(parents=True, exist_ok=True)
        run_dir = log_root / dt.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
        run_dir.mkdir()
        print('Scheduler logs:', run_dir, flush=True)
        with open(run_dir / 'scheduler_manifest.json', 'x', encoding='utf-8') as stream:
            json.dump({'experiment': experiment, 'navigation_mode': navigation_mode, 'thinking': thinking, 'target_reference_manifest': str(MANIFEST),
                       'initial_completed_ids': sorted(results, key=int),
                       'initial_results_sha256': hashlib.sha256(before).hexdigest(),
                       'batch_size': args.batch_size, 'rest_seconds': args.rest_seconds,
                       'model': MODEL, 'python': args.python, 'target_order': order,
                       'source_sha256': fingerprint, 'restart_ollama': getattr(args, 'restart_ollama', True),
                       'ollama_cpus': getattr(args, 'ollama_cpus', 'auto'),
                       'selected_episode_ids': run_order,
                       'skip_episode_ids': sorted(skipped, key=int)}, stream, indent=2)
            stream.write('\n')
            stream.flush()
            os.fsync(stream.fileno())
        stop = threading.Event()
        errors = []
        def run_monitor():
            try:
                monitor(run_dir / 'resources.csv', stop)
            except Exception as error:
                errors.append(error)
                stop.set()
        thread = threading.Thread(target=run_monitor, daemon=True)
        watch = KernelWatch(run_dir)
        next_check = 0
        def check_health():
            nonlocal next_check
            if errors:
                raise RuntimeError('Resource monitor failed: {}'.format(errors[0]))
            if time.monotonic() >= next_check:
                watch.check()
                service.verify_affinity(getattr(args, 'ollama_cpus', 'auto'))
                next_check = time.monotonic() + 5
        thread.start()
        try:
            batch = 0
            while any(episode not in results and episode not in deferred for episode in run_order):
                check_health()
                with lock(str(results_path) + '.lock'):
                    validate_experiment(experiment, navigation_mode, thinking, results_path)
                    current, checked = read_results(results_path, order)
                    if current != before:
                        raise RuntimeError('Results changed outside the batch scheduler')
                    failure_before = failure_path.read_bytes() if failure_path.exists() else b''
                selected = [episode for episode in run_order if episode not in checked and episode not in deferred][:args.batch_size]
                batch += 1
                print('Batch {}: {} (completed {}/{})'.format(batch, ','.join(selected), len(results), len(order)), flush=True)
                env = os.environ.copy()
                env['RETHINK_RESUME_COUNT'] = str(len(results))
                env.pop('RETHINK_EXPECT_NEXT', None)
                child = None
                start = None
                with open(run_dir / ('batch_{:03d}.log'.format(batch)), 'x', encoding='utf-8') as log:
                    log.write('Selected IDs: {}\n'.format(','.join(selected)))
                    log.flush()
                    try:
                        child = subprocess.Popen(command(args.python, selected, experiment, navigation_mode, thinking), cwd=str(ROOT), env=env,
                                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        identity = process_identity(child.pid)
                        if identity is None:
                            raise RuntimeError('Cannot establish evaluation process identity')
                        start = identity[3]
                        while child.poll() is None:
                            check_health()
                            time.sleep(1)
                        code = child.returncode
                    except BaseException:
                        if child is not None and start is not None:
                            stop_group(child, start)
                        raise
                    finally:
                        log.flush()
                        os.fsync(log.fileno())
                if code != 0:
                    stop_group(child, start)
                    raise RuntimeError('Batch {} exited with code {}; see its log'.format(batch, code))
                if group_members(child.pid, start):
                    raise RuntimeError('Batch process group still exists; inspect remaining simulator processes')
                with open(run_dir / ('batch_{:03d}.log'.format(batch)), encoding='utf-8', errors='replace') as log:
                    if any('Stopping evaluation: local Ollama is unreachable' in line for line in log):
                        raise RuntimeError('Local Ollama is unavailable; stopping batches')
                with lock(str(results_path) + '.lock'):
                    timeout_ids = new_timeout_ids(failure_path, failure_before)
                    before, results = verify_batch(results_path, order, before, results, selected, timeout_ids)
                newly_deferred = set(selected) - set(results)
                if newly_deferred:
                    deferred.update(newly_deferred)
                    with open(run_dir / 'deferred_timeouts.jsonl', 'a', encoding='utf-8') as stream:
                        stream.write(json.dumps({'batch': batch, 'episode_ids': sorted(newly_deferred, key=int)}) + '\n')
                        stream.flush()
                        os.fsync(stream.fileno())
                    print('Deferred timed-out episodes: {}'.format(','.join(sorted(newly_deferred, key=int))), flush=True)
                print('Batch complete: {}/{}; results SHA-256 {}'.format(
                    len(results), len(order), hashlib.sha256(before).hexdigest()), flush=True)
                if not any(episode not in results and episode not in deferred for episode in run_order):
                    break
                if getattr(args, 'max_batches', None) and batch >= args.max_batches:
                    print('Batch limit reached; results saved.', flush=True)
                    return
                check_health()
                print('Recycling Ollama and resting {} seconds'.format(args.rest_seconds), flush=True)
                between_batches(args, run_dir)
                deadline = time.monotonic() + args.rest_seconds
                while time.monotonic() < deadline:
                    check_health()
                    time.sleep(max(0, min(1, deadline - time.monotonic())))
                check_health()
                service.verify_ready(getattr(args, 'ollama_cpus', 'auto'))
            pending = [episode for episode in run_order if episode not in results]
            if pending:
                if not set(pending) <= deferred:
                    raise RuntimeError('Unexpected unfinished episodes: {}'.format(','.join(pending)))
                print('Scheduled evaluation complete: {}/{}; deferred pending IDs: {}'.format(
                    len(results), len(order), ','.join(pending)), flush=True)
            else:
                print('All {} selected episodes have valid unique records ({} of {} full targets complete).'.format(
                    len(run_order), len(results), len(order)), flush=True)
        finally:
            stop.set()
            thread.join(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp-name', dest='experiment', default=DEFAULT_EXPERIMENT)
    parser.add_argument('--navigation-mode', choices=('baseline', 'joint'), default='baseline')
    parser.add_argument('--thinking', action='store_true')
    parser.add_argument('--batch-size', type=int, default=5)
    parser.add_argument('--rest-seconds', type=int, default=60)
    parser.add_argument('--max-batches', type=int, help='Stop after this many completed batches')
    restart = parser.add_mutually_exclusive_group()
    restart.add_argument('--restart-ollama', dest='restart_ollama', action='store_true')
    restart.add_argument('--no-restart-ollama', dest='restart_ollama', action='store_false')
    parser.set_defaults(restart_ollama=True)
    parser.add_argument('--ollama-cpus', default='auto', help='auto, none, or an online CPU list')
    parser.add_argument('--confirm-exclusive-ollama', action='store_true',
                        help='Confirm no other users or jobs use this Ollama service')
    parser.add_argument('--no-initialize-ollama', action='store_true',
                        help='Fail if the root helper or requested configuration is missing')
    parser.add_argument('--initialize-only', action='store_true',
                        help='Initialize or verify Ollama and exit before evaluation')
    parser.add_argument('--episode-ids', default=None,
                        help='Comma-separated target IDs for this run; full evaluation target stays unchanged')
    parser.add_argument('--skip-episode-ids', default=None,
                        help='Comma-separated IDs to defer; defaults to 810 only when no episode selection is given')
    parser.add_argument('--python', default=str(Path.home() / 'anaconda3/envs/opennav/bin/python'))
    args = parser.parse_args()
    if args.batch_size <= 0 or args.rest_seconds < 0 or (args.max_batches is not None and args.max_batches <= 0):
        parser.error('batch-size must be positive and rest-seconds nonnegative')
    def terminate(signum, frame):
        raise KeyboardInterrupt('termination signal {}'.format(signum))
    signal.signal(signal.SIGTERM, terminate)
    try:
        if args.initialize_only:
            service.ensure_initialized(args.ollama_cpus, args.confirm_exclusive_ollama,
                                       not args.no_initialize_ollama)
            print('Ollama initialization verified.', flush=True)
        else:
            run(args)
    except (Exception, KeyboardInterrupt) as error:
        print('Scheduler stopped: {}'.format(error or 'interrupted'), file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
