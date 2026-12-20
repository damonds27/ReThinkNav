"""Structured joint navigation decisions, with no Habitat dependency."""
import json
import math
import re
import time
from copy import deepcopy


class JointError(Exception):
    """Invalid decisions remain pending rather than producing an evaluation."""


def sensor_view(key):
    """Map rgb/depth and their degree-suffixed sensor UUIDs independently of dict order."""
    suffix = key.partition('_')[2]
    return str(round(float(suffix or 0) / 30) % 12)


def joint_waypoints(angles, distances, views):
    """Keep each predictor action, including multiple actions sharing one camera."""
    if len(angles) != len(distances):
        raise JointError('Mismatched waypoint angles and distances')
    candidates, images = {}, {}
    for index, (angle, distance) in enumerate(zip(angles, distances)):
        # Match Policy_ViewSelection's 120 clockwise bins, including 15-degree ties.
        clockwise = round(-math.degrees(angle) / 3) % 120
        view = (-((clockwise + 5) // 10)) % 12
        turn = round((math.degrees(angle) + 180) % 360 - 180, 3)
        direction = ('forward' if turn == 0 else 'backward' if abs(turn) == 180
                     else 'left' if turn > 0 else 'right')
        key = str(index)
        candidates[key] = dict(angle=float(angle), distance=float(distance),
                               turn_deg=turn, direction=direction, view_id=view,
                               camera_deg=(view * 30 + 180) % 360 - 180)
        images[key] = views[str(view)]['rgb']
    return candidates, images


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

    def request(self, phase, payload, images, validator, episode, step, max_attempts=2):
        for attempt in range(1, max_attempts + 1):
            start = time.perf_counter()
            before = len(self.client.request_stats)
            event = {'episode_id': str(episode), 'step': step, 'phase': phase, 'format_attempt': attempt}
            try:
                response = self.client.gpt_infer(self.prompts[phase], json.dumps(payload, ensure_ascii=False), images=images,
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
        # A camera may show several distinct actions. Send its pixels only once.
        view_numbers, unique_images, mapping = {}, [], []
        for key in ordered:
            view = candidates[key].get('view_id', key)
            if view not in view_numbers:
                unique_images.append(images[key])
                view_numbers[view] = len(unique_images)
            mapping.append({'image': view_numbers[view], 'waypoint': key})
        payload = {'instruction': state['instruction'], 'task_state': state, 'history': history,
                   'geometry': ('Waypoint IDs are local to this step, not directions. Angle is in radians '
                                'counterclockwise from forward. turn_deg is the exact signed turn in degrees '
                                '(positive left, negative right, zero forward). Distance is in meters. '
                                'camera_deg is the image center, not the action. Multiple actions may share a view.'),
                   'relative_movements': movement, 'candidates': [dict(id=x, **candidates[x]) for x in ordered],
                   'image_mapping': mapping,
                   'loop_evidence': loop, 'force_move': force_move}
        return self.request('decision', payload, unique_images,
                            lambda result: validate_decision(result, state, candidates, force_move), episode, step)

    def confirm(self, state, history, candidates, images, episode, step):
        ordered = sorted(candidates, key=int)
        payload = {'instruction': state['instruction'], 'final_stop_requirement': state['final_stop_requirement'],
                   'task_state': state, 'history': history,
                   'image_mapping': [{'image': i + 1, 'waypoint': x} for i, x in enumerate(ordered)]}
        def validate(value):
            if type(value.get('confirm_stop')) is not bool or not isinstance(value.get('reason'), str) or not value['reason'].strip():
                raise ValueError('invalid stop confirmation')
            return value
        return self.request('confirm', payload, [images[x] for x in ordered], validate, episode, step)
