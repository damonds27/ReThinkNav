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
import urllib.request

ROOT = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('episode_resume', ROOT / 'vlnce_baselines/common/episode_resume.py')
resume = importlib.util.module_from_spec(spec)
spec.loader.exec_module(resume)
load_episode_results = resume.load_episode_results
EXPERIMENT = 'VL-nothink-batch-100-retry'
MANIFEST = ROOT / 'logs/experiment_artifacts' / EXPERIMENT / '20261219_005511_109221/run_manifest.json'
RESULTS = ROOT / 'logs/eval_results' / EXPERIMENT / 'realtime_stats_rank0.jsonl'
MODEL = 'qwen3.8:27b'
HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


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


def unload_model():
    request = urllib.request.Request('http://127.0.0.1:11434/api/generate',
        data=json.dumps({'model': MODEL, 'keep_alive': 0, 'stream': False}).encode(),
        headers={'Content-Type': 'application/json'}, method='POST')
    with HTTP.open(request, timeout=30) as response:
        json.load(response)
    deadline = time.monotonic() + 30
    while True:
        with HTTP.open('http://127.0.0.1:11434/api/ps', timeout=10) as response:
            models = json.load(response)['models']
        if not any(m.get('name') == MODEL or m.get('model') == MODEL for m in models):
            return
        if time.monotonic() >= deadline:
            raise RuntimeError('Ollama did not confirm model unload')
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


def run(args):
    os.chdir(ROOT)
    order = ordered_targets()
    experiment = getattr(args, 'experiment', EXPERIMENT)
    navigation_mode = getattr(args, 'navigation_mode', 'baseline')
    thinking = getattr(args, 'thinking', False)
    results_path = RESULTS if experiment == EXPERIMENT else ROOT / 'logs/eval_results' / experiment / 'realtime_stats_rank0.jsonl'
    validate_experiment(experiment, navigation_mode, thinking, results_path)
    skipped = (resume.select_episode_ids(args.skip_episode_ids, set(order))
               if args.skip_episode_ids else set())
    deferred = set(skipped)
    failure_path = results_path.parent / 'api_failures_rank0.jsonl'
    # Use a separate controller lock: the evaluation itself locks its results file.
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with lock(str(results_path) + '.batch-controller.lock'):
        with lock(str(results_path) + '.lock'):
            before, results = read_results(results_path, order)
        log_root = ROOT / 'logs/batch_scheduler' / experiment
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
        thread.start()
        try:
            batch = 0
            while any(episode not in results and episode not in deferred for episode in order):
                if errors:
                    raise RuntimeError('Resource monitor failed: {}'.format(errors[0]))
                with lock(str(results_path) + '.lock'):
                    validate_experiment(experiment, navigation_mode, thinking, results_path)
                    current, checked = read_results(results_path, order)
                    if current != before:
                        raise RuntimeError('Results changed outside the batch scheduler')
                    failure_before = failure_path.read_bytes() if failure_path.exists() else b''
                selected = [episode for episode in order if episode not in checked and episode not in deferred][:args.batch_size]
                batch += 1
                print('Batch {}: {} (completed {}/{})'.format(batch, ','.join(selected), len(results), len(order)), flush=True)
                env = os.environ.copy()
                env['RETHINK_RESUME_COUNT'] = str(len(results))
                env.pop('RETHINK_EXPECT_NEXT', None)
                child = None
                with open(run_dir / ('batch_{:03d}.log'.format(batch)), 'x', encoding='utf-8') as log:
                    log.write('Selected IDs: {}\n'.format(','.join(selected)))
                    log.flush()
                    try:
                        child = subprocess.Popen(command(args.python, selected, experiment, navigation_mode, thinking), cwd=str(ROOT), env=env,
                                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                        while child.poll() is None:
                            if errors:
                                raise RuntimeError('Resource monitor failed: {}'.format(errors[0]))
                            time.sleep(1)
                        code = child.returncode
                    except BaseException:
                        if child is not None and child.poll() is None:
                            os.killpg(child.pid, signal.SIGTERM)
                            try:
                                child.wait(timeout=15)
                            except subprocess.TimeoutExpired:
                                os.killpg(child.pid, signal.SIGKILL)
                                child.wait()
                        raise
                    finally:
                        log.flush()
                        os.fsync(log.fileno())
                if code != 0:
                    raise RuntimeError('Batch {} exited with code {}; see its log'.format(batch, code))
                try:
                    os.killpg(child.pid, 0)
                except ProcessLookupError:
                    pass
                else:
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
                if not any(episode not in results and episode not in deferred for episode in order):
                    break
                print('Unloading {} and resting {} seconds'.format(MODEL, args.rest_seconds), flush=True)
                unload_model()
                deadline = time.monotonic() + args.rest_seconds
                while time.monotonic() < deadline:
                    if errors:
                        raise RuntimeError('Resource monitor failed: {}'.format(errors[0]))
                    time.sleep(min(1, deadline - time.monotonic()))
            pending = [episode for episode in order if episode not in results]
            if pending:
                if not set(pending) <= deferred:
                    raise RuntimeError('Unexpected unfinished episodes: {}'.format(','.join(pending)))
                print('Scheduled evaluation complete: {}/{}; deferred pending IDs: {}'.format(
                    len(results), len(order), ','.join(pending)), flush=True)
            else:
                print('All {} target episodes have valid unique records.'.format(len(order)), flush=True)
        finally:
            stop.set()
            thread.join(timeout=10)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp-name', dest='experiment', default=EXPERIMENT)
    parser.add_argument('--navigation-mode', choices=('baseline', 'joint'), default='baseline')
    parser.add_argument('--thinking', action='store_true')
    parser.add_argument('--batch-size', type=int, default=10)
    parser.add_argument('--rest-seconds', type=int, default=300)
    parser.add_argument('--skip-episode-ids', default='',
                        help='Comma-separated target IDs to defer; existing results are preserved')
    parser.add_argument('--python', default=str(Path.home() / 'anaconda3/envs/opennav/bin/python'))
    args = parser.parse_args()
    if args.batch_size <= 0 or args.rest_seconds < 0:
        parser.error('batch-size must be positive and rest-seconds nonnegative')
    def terminate(signum, frame):
        raise KeyboardInterrupt('termination signal {}'.format(signum))
    signal.signal(signal.SIGTERM, terminate)
    try:
        run(args)
    except (Exception, KeyboardInterrupt) as error:
        print('Scheduler stopped: {}'.format(error or 'interrupted'), file=sys.stderr, flush=True)
        sys.exit(1)


if __name__ == '__main__':
    main()
