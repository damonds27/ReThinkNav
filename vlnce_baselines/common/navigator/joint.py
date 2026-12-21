"""Structured joint navigation decisions, with no Habitat dependency."""
import json
import re
import time
from copy import deepcopy


class JointError(Exception):
    """Invalid decisions remain pending rather than producing an evaluation."""


def json_object(text):
    cleaned = re.sub(r'<think>.*?</think>', '', text or '', flags=re.DOTALL).strip()
    fenced = re.fullmatch(r'```(?:json)?\s*([\s\S]*?)\s*```', cleaned, flags=re.IGNORECASE)
    if fenced:
        cleaned = fenced.group(1)
    try:
        value = json.loads(cleaned)
    except json.JSONDecodeError:
        # Recover only redundant trailing closing braces after a complete object.
        value, end = json.JSONDecoder().raw_decode(cleaned)
        if not re.fullmatch(r'\s*}\s*', cleaned[end:]):
            raise
    if not isinstance(value, dict):
        raise ValueError('expected JSON object')
    return value


def parse_instruction(instruction, value):
    tasks, stop = value.get('tasks'), value.get('final_stop_requirement')
    if not isinstance(tasks, list) or not tasks or not isinstance(stop, str) or not stop.strip() or stop not in instruction:
        raise ValueError('missing tasks or untraceable stop requirement')
    covered = [False] * len(instruction)
    seen = set()
    for task in tasks:
        if not isinstance(task, dict) or type(task.get('id')) is not int or task['id'] in seen:
            raise ValueError('task IDs must be unique integers')
        source, objective = task.get('source'), task.get('objective')
        if not isinstance(source, str) or not source.strip() or not isinstance(objective, str) or not objective.strip():
            raise ValueError('task source and objective required')
        starts = [m.start() for m in re.finditer(re.escape(source), instruction)]
        if not starts:
            raise ValueError('source is not a literal instruction span')
        for start in starts:
            for index in range(start, start + len(source)):
                covered[index] = True
        seen.add(task['id'])
    # The separately validated stop requirement also covers original text.
    for match in re.finditer(re.escape(stop), instruction):
        for index in range(match.start(), match.end()):
            covered[index] = True
    # Preserve omitted original text as explicit context instead of aborting navigation.
    uncovered = [m.group() for m in re.finditer(r'\S+', instruction)
                 if any(instruction[i].isalnum() and not covered[i]
                        for i in range(m.start(), m.end()))]
    return {'instruction': instruction, 'final_stop_requirement': stop,
            'uncovered_instruction_tokens': uncovered,
            'tasks': [dict(id=t['id'], source=t['source'], objective=t['objective'], status='pending', evidence=None)
                      for t in tasks]}


def validate_decision(value, state, candidates, force_move=False):
    updates = value.get('progress_updates')
    if not isinstance(updates, list) or type(value.get('stop_requested')) is not bool:
        raise ValueError('updates and boolean stop_requested required')
    if not isinstance(value.get('reason'), str) or not value['reason'].strip() or not isinstance(value.get('current_objective'), str) or not value['current_objective'].strip():
        raise ValueError('objective and reason required')
    ids = {t['id'] for t in state['tasks']}
    seen = set()
    for update in updates:
        if not isinstance(update, dict) or type(update.get('task_id')) is not int or update['task_id'] not in ids or update['task_id'] in seen:
            raise ValueError('unknown or duplicate task ID')
        if update.get('status') not in ('pending', 'uncertain', 'done') or not isinstance(update.get('evidence'), str) or not update['evidence'].strip():
            raise ValueError('invalid task status or evidence')
        seen.add(update['task_id'])
    if force_move and value['stop_requested']:
        raise ValueError('a rejected stop requires a new movement decision')
    if not value['stop_requested'] and str(value.get('next_waypoint')) not in candidates:
        raise ValueError('waypoint is not a current candidate')
    return value


def apply_updates(state, updates):
    updated = deepcopy(state)
    by_id = {task['id']: task for task in updated['tasks']}
    changes = []
    for update in updates:
        task = by_id[update['task_id']]
        changes.append({'task_id': task['id'], 'previous_status': task['status'], 'status': update['status'], 'evidence': update['evidence']})
        task['status'], task['evidence'] = update['status'], update['evidence']
    return updated, changes


def loop_evidence(loop_info, history):
    if not loop_info:
        return None
    matched = loop_info.get('matched_step')
    records = [record for record in history if record['step'] >= matched] if isinstance(matched, int) else []
    return {'match': loop_info, 'history_available': bool(records and records[0]['step'] == matched), 'records': records}


def object_schema(properties):
    return {'type': 'object', 'properties': properties,
            'required': list(properties), 'additionalProperties': False}


def response_schema(phase, payload):
    string = {'type': 'string'}
    boolean = {'type': 'boolean'}
    if phase == 'initialize':
        schema = object_schema({
            'tasks': {'type': 'array', 'items': object_schema({
                'id': {'type': 'integer'}, 'source': string, 'objective': string})},
            'final_stop_requirement': string})
    elif phase == 'decision':
        ids = [task['id'] for task in payload['task_state']['tasks']]
        waypoints = [str(candidate['id']) for candidate in payload['candidates']]
        force_move = payload['force_move']
        common = {
            'progress_updates': {'type': 'array', 'items': object_schema({
                'task_id': {'type': 'integer', 'enum': ids},
                'status': {'type': 'string', 'enum': ['pending', 'uncertain', 'done']},
                'evidence': string})},
            'current_objective': string, 'reason': string}
        move = object_schema(dict(common, next_waypoint={'type': 'string', 'enum': waypoints},
                                  stop_requested={'type': 'boolean', 'enum': [False]}))
        stop = object_schema(dict(common, next_waypoint={'type': 'null'},
                                  stop_requested={'type': 'boolean', 'enum': [True]}))
        schema = move if force_move else {'anyOf': [move, stop]}
    elif phase == 'confirm':
        schema = object_schema({'confirm_stop': boolean, 'reason': string})
    else:
        raise ValueError('unknown joint phase')
    return {'type': 'json_schema', 'json_schema': {
        'name': 'joint_' + phase, 'strict': True, 'schema': schema}}


class JointNavigator:
    def __init__(self, client, event_log, prompts):
        self.client, self.event_log, self.prompts = client, event_log, prompts

    def request(self, phase, payload, images, validator, episode, step, max_attempts=2, prompt_key=None):
        for attempt in range(1, max_attempts + 1):
            start = time.perf_counter()
            before = len(self.client.request_stats)
            event = {'episode_id': str(episode), 'step': step, 'phase': phase, 'format_attempt': attempt}
            if phase == 'decision':
                event['prompt'] = prompt_key or phase
            try:
                response = self.client.gpt_infer(self.prompts[prompt_key or phase], json.dumps(payload, ensure_ascii=False), images=images,
                                                 response_format=response_schema(phase, payload))
                event['response'] = response
                result = validator(json_object(response))
                event.update(success=True, error=None)
                return result
            except (ValueError, TypeError, KeyError) as error:
                event.update(success=False, error=str(error))
            except Exception as error:
                event.update(success=False, error=type(error).__name__)
                raise
            finally:
                event['elapsed_seconds'] = time.perf_counter() - start
                event['api_attempts'] = self.client.last_attempt_count
                event['usage'] = self.client.request_stats[-1] if len(self.client.request_stats) > before else None
                self.event_log(event)
        raise JointError('{} output invalid after {} attempts'.format(phase, max_attempts))

    def initialize(self, instruction, episode):
        return self.request('initialize', {'instruction': instruction}, None,
                            lambda result: parse_instruction(instruction, result), episode, 0)

    def decide(self, state, history, candidates, images, movement, loop, episode, step, force_move=False):
        ordered = sorted(candidates, key=int)
        payload = {'instruction': state['instruction'], 'task_state': state, 'history': history,
                   'relative_movements': movement, 'candidates': [dict(id=x, **candidates[x]) for x in ordered],
                   'image_mapping': [{'image': i + 1, 'waypoint': x} for i, x in enumerate(ordered)],
                   'loop_evidence': loop, 'force_move': force_move}
        return self.request('decision', payload, [images[x] for x in ordered],
                            lambda result: validate_decision(result, state, candidates, force_move), episode, step,
                            prompt_key='decision_loop' if loop is not None else 'decision')

    def confirm(self, state, history, candidates, images, episode, step):
        ordered = sorted(candidates, key=int)
        payload = {'instruction': state['instruction'], 'final_stop_requirement': state['final_stop_requirement'],
                   'task_state': state, 'history': history,
                   'image_mapping': [{'image': i + 1, 'waypoint': x} for i, x in enumerate(ordered)]}
        def validate(value):
            if type(value.get('confirm_stop')) is not bool or not isinstance(value.get('reason'), str) or not value['reason'].strip():
                raise ValueError('invalid stop confirmation')
            return value
        return self.request('confirm', payload, [images[x] for x in ordered], validate, episode, step,
                            max_attempts=1)

    def decide_with_stop(self, state, history, candidates, images, movement, loop, episode, step,
                         set_stage):
        set_stage('joint_decision')
        decision = self.decide(state, history, candidates, images, movement, loop, episode, step)
        state, changes = apply_updates(state, decision['progress_updates'])
        self.event_log(dict(episode_id=str(episode), step=step, phase='decision_result',
                            decision=decision, changes=changes))
        if not decision['stop_requested']:
            return state, decision, changes, False
        if step >= 6:
            self.event_log(dict(episode_id=str(episode), step=step, phase='stop_result',
                                accepted=True, reason='step_threshold'))
            return state, decision, changes, True
        set_stage('joint_stop_confirm')
        confirmation = self.confirm(state, history, candidates, images, episode, step)
        self.event_log(dict(episode_id=str(episode), step=step, phase='stop_confirmation',
                            result=confirmation))
        if confirmation['confirm_stop']:
            self.event_log(dict(episode_id=str(episode), step=step, phase='stop_result',
                                accepted=True, reason='confirmed'))
            return state, decision, changes, True
        set_stage('joint_decision_after_stop_rejection')
        decision = self.decide(state, history, candidates, images, movement, loop, episode, step,
                               force_move=True)
        state, more_changes = apply_updates(state, decision['progress_updates'])
        changes += more_changes
        self.event_log(dict(episode_id=str(episode), step=step, phase='decision_result',
                            decision=decision, changes=more_changes, after_stop_rejection=True))
        return state, decision, changes, False
