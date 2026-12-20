"""Summarize an evaluation run using its results, step CSV and navigation log."""
import argparse
import collections
import csv
import importlib.util
import json
import math
import re
from pathlib import Path


def load_visualization():
    path = Path(__file__).parent / 'visualization' / 'trajectory.py'
    spec = importlib.util.spec_from_file_location('analysis_trajectory', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_nav(paths):
    attempts = collections.defaultdict(list)
    for path in paths:
        episode = None
        attempt = None
        with path.open(encoding='utf-8', errors='replace') as stream:
            for line in stream:
                header = re.search(r'The current episode id is (\d+)', line)
                if header:
                    episode = header.group(1)
                    continue
                step = re.search(r'\| -+ Step (\d+) -+', line)
                if step and episode is not None:
                    number = int(step.group(1))
                    if number == 0 or attempt is None or attempt['episode'] != episode:
                        attempt = {'episode': episode, 'steps': [], 'loop_checks': 0, 'loop_triggers': 0,
                                   'invalid_predictions': 0, 'prediction_retries': 0, 'completion_reformats': 0}
                        attempts[episode].append(attempt)
                    attempt['steps'].append(number)
                if attempt is None or attempt['episode'] != episode:
                    continue
                message = line.split(' | ', 1)[-1].strip()
                if re.fullmatch(r'=+ Detect Loop =+', message):
                    attempt['loop_checks'] += 1
                elif message == 'loop_flags: True':
                    attempt['loop_triggers'] += 1
                elif message.startswith('Invalid prediction. Valid options:'):
                    attempt['invalid_predictions'] += 1
                elif message.startswith('Viewpoint prediction attempt 2:'):
                    attempt['prediction_retries'] += 1
                elif message.startswith('Completion reformat:'):
                    attempt['completion_reformats'] += 1
    return attempts


def summarize(experiment, run_dir, logs_dir):
    run_dir = Path(run_dir).resolve()
    logs_dir = Path(logs_dir).resolve()
    manifest = json.loads((run_dir / 'run_manifest.json').read_text())
    if manifest['experiment_name'] != experiment or manifest['run_timestamp'] != run_dir.name:
        raise ValueError('Run manifest does not match experiment and directory')
    trajectory = load_visualization()
    records = trajectory.read_results(logs_dir, experiment)
    results = {}
    unresolved = []
    for episode, record in records.items():
        try:
            directory, _ = trajectory.match_run(logs_dir, experiment, episode, record)
        except (ValueError, KeyError, OSError):
            unresolved.append(episode)
            continue
        if directory.resolve() == run_dir:
            results[episode] = record
    steps = collections.defaultdict(list)
    csv_files = sorted(run_dir.glob('step_stats*.csv'))
    for file in csv_files:
        with file.open(newline='', encoding='utf-8') as stream:
            for row in csv.DictReader(stream):
                steps[str(row['episode_id'])].append(row)
    logs = sorted((run_dir / 'nav_log').glob('*.log'))
    attempts = parse_nav(logs)
    maximum = manifest.get('navigation', {}).get('maximum_steps')
    rows = []
    duplicates = {}
    incomplete = {}
    for episode in sorted(set(results) | set(steps) | set(attempts), key=int):
        record = results.get(episode)
        metrics = record.get('metrics', {}) if record else {}
        entries = steps.get(episode, [])
        numbers = [int(row['step']) for row in entries]
        counts = collections.Counter(numbers)
        repeated = {str(k): v for k, v in counts.items() if v > 1}
        if repeated:
            duplicates[episode] = repeated
        consecutive = bool(entries) and numbers == list(range(len(numbers)))
        unique_attempt = len(attempts.get(episode, [])) == 1
        complete_csv = bool(record) and consecutive and unique_attempt
        log_attempt = attempts.get(episode, [None])[0] if unique_attempt else None
        complete_log = complete_csv and log_attempt and log_attempt['steps'] == numbers
        if not record or not complete_csv:
            incomplete[episode] = {'has_result_for_run': bool(record), 'csv_steps': numbers,
                                   'logged_attempts': len(attempts.get(episode, []))}
        row = {'episode_id': episode, 'status': 'completed' if record else 'unconfirmed',
               'success': metrics.get('success'), 'oracle_success': metrics.get('oracle_success'),
               'distance_to_goal': metrics.get('distance_to_goal'), 'spl': metrics.get('spl'),
               'ndtw': metrics.get('ndtw'), 'steps_taken': metrics.get('steps_taken'),
               'step_rows': len(entries), 'step_data_complete': bool(complete_csv),
               'nav_log_complete': bool(complete_log)}
        for key in ('step_time_s', 'llm_time_s', 'llm_request_count', 'prompt_tokens', 'completion_tokens', 'total_tokens'):
            vals = [x.get(key, '') for x in entries]
            row[key] = (sum(float(v) for v in vals) if complete_csv and all(v != '' for v in vals) else None)
        row['mean_step_time_s'] = row['step_time_s'] / len(entries) if row['step_time_s'] is not None else None
        row['api_transport_retries'] = None
        for key in ('loop_checks', 'loop_triggers', 'invalid_predictions', 'prediction_retries', 'completion_reformats'):
            row[key] = log_attempt[key] if complete_log else None
        row['reached_maximum_steps'] = (metrics['steps_taken'] >= maximum if complete_csv and maximum is not None and isinstance(metrics.get('steps_taken'), (int, float)) else None)
        rows.append(row)
    target = {str(x) for x in manifest['dataset']['target_episode_ids']}
    summary = {'experiment': experiment, 'run_timestamp': run_dir.name, 'target_count': len(target),
               'completed_in_this_run': len(results), 'target_missing_from_run': sorted(target-set(results), key=int),
               'unresolved_result_run': sorted(unresolved, key=int), 'csv_rows': sum(map(len, steps.values())),
               'csv_episode_count': len(steps), 'nav_episode_count': len(attempts),
               'duplicate_csv_steps': duplicates, 'incomplete_or_ambiguous': incomplete,
               'multiple_logged_attempts': {k: len(v) for k, v in attempts.items() if len(v) > 1},
               'sources': {'manifest': str(run_dir / 'run_manifest.json'),
                           'results': str(logs_dir / 'eval_results' / experiment / 'realtime_stats_rank0.jsonl'),
                           'step_csv': list(map(str, csv_files)), 'navigation_logs': list(map(str, logs))},
               'notes': ['Null means unknown. Timing and token totals cover only CSV rows for a single unambiguous completed attempt.',
                         'Request count covers successful calls. Their duration includes any failed retries and backoff preceding a successful call; exhausted requests are omitted.',
                         'Token sums reflect available usage values and may omit requests without usage.',
                         'Prediction retries count second viewpoint prediction attempts; API transport retries are not recorded and remain unknown.',
                         'Maximum step uses steps_taken against the configured limit; the final executed step index is limit minus one.',
                         'Run attribution uses result provenance or latest eligible manifest at result time; attribution without provenance is inferred.']}
    return rows, summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--exp-name', required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--logs-dir', default='logs')
    args = parser.parse_args()
    rows, summary = summarize(args.exp_name, args.run_dir, args.logs_dir)
    output = Path(args.logs_dir) / 'analysis' / args.exp_name / summary['run_timestamp']
    output.mkdir(parents=True, exist_ok=True)
    for name in ('episode_stats.csv', 'summary.json'):
        if (output / name).exists():
            raise FileExistsError('Refusing to overwrite ' + str(output / name))
    with (output / 'episode_stats.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else ['episode_id'])
        writer.writeheader()
        writer.writerows(rows)
    with (output / 'summary.json').open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
        stream.write('\n')
    print('Wrote statistics to', output)


if __name__ == '__main__':
    main()
