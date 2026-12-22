"""Structured joint navigation decisions, with no Habitat dependency."""
import json
import math
import uuid
import re
import time
from copy import deepcopy
from openai import APITimeoutError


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
    goal = value.get('global_goal')
    stages = value.get('navigation_stages')
    ambiguities = value.get('ambiguities')
    if not isinstance(goal, dict) or not isinstance(stages, list) or not stages:
        raise ValueError('global goal and navigation stages are required')
    visual_goal = value.get('visual_goal')
    destination, visual_target, completion = (goal.get('destination'), goal.get('visual_target'),
                                               goal.get('completion_condition'))
    if not isinstance(visual_goal, str) or not visual_goal.strip():
        raise ValueError('visual_goal is required')
    if not all(isinstance(item, str) and item.strip() for item in (destination, completion)):
        raise ValueError('global destination and completion condition are required')
    if not isinstance(visual_target, list) or not all(isinstance(item, str) and item.strip() for item in visual_target):
        raise ValueError('visual_target must contain non-empty strings')
    if not isinstance(ambiguities, list) or not all(isinstance(item, str) for item in ambiguities):
        raise ValueError('ambiguities must be a list of strings')
    seen, parsed_stages = set(), []
    for stage in stages:
        if not isinstance(stage, dict) or type(stage.get('id')) is not int or stage['id'] in seen:
            raise ValueError('stage IDs must be unique integers')
        objective, cues = stage.get('objective'), stage.get('visual_cues')
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError('stage objective is required')
        if not isinstance(cues, list) or not all(isinstance(item, str) and item.strip() for item in cues):
            raise ValueError('visual_cues must contain non-empty strings')
        seen.add(stage['id'])
        parsed_stages.append(dict(id=stage['id'], objective=objective, visual_cues=cues,
                                  status='pending', evidence=None))
    parsed_stages.sort(key=lambda item: item['id'])
    return {'instruction': instruction,
            'visual_goal': visual_goal,
            'global_goal': {'destination': destination, 'visual_target': visual_target,
                            'completion_condition': completion},
            'navigation_stages': parsed_stages, 'ambiguities': ambiguities}


def validate_decision(value, state, candidates, force_move=False):
    updates = value.get('progress_updates')
    if not isinstance(updates, list) or type(value.get('stop_requested')) is not bool:
        raise ValueError('updates and boolean stop_requested required')
    if not isinstance(value.get('reason'), str) or not value['reason'].strip() or not isinstance(value.get('current_objective'), str) or not value['current_objective'].strip():
        raise ValueError('objective and reason required')
    ids, seen = {stage['id'] for stage in state['navigation_stages']}, set()
    for update in updates:
        if not isinstance(update, dict) or type(update.get('stage_id')) is not int or update['stage_id'] not in ids or update['stage_id'] in seen:
            raise ValueError('unknown or duplicate stage ID')
        if update.get('status') not in ('pending', 'uncertain', 'done') or not isinstance(update.get('evidence'), str) or not update['evidence'].strip():
            raise ValueError('invalid stage status or evidence')
        seen.add(update['stage_id'])
    if force_move and value['stop_requested']:
        raise ValueError('a rejected stop requires a new movement decision')
    if value['stop_requested']:
        if value.get('next_waypoint') is not None:
            raise ValueError('next_waypoint must be null when stopping')
    elif str(value.get('next_waypoint')) not in candidates:
        raise ValueError('waypoint is not a current candidate')
    return value


def normalize_feedback(value, last_action):
    """Supplemental model claims never weaken core decision validation."""
    value = deepcopy(value)
    warnings = []
    expectation = value.get('next_action_expectation')
    if ('next_action_expectation' not in value or
            (expectation is not None and not (isinstance(expectation, str)
             and expectation.strip() and len(expectation) <= 400))):
        expectation = None
        warnings.append('missing_or_invalid_next_action_expectation')
    if value['stop_requested']:
        expectation = None
    value['next_action_expectation'] = expectation
    feedback = value.get('last_action_feedback')
    available = last_action and last_action.get('availability') == 'available'
    valid = (isinstance(feedback, dict)
             and set(feedback) == {'execution_id', 'assessment', 'evidence'}
             and feedback.get('assessment') in ('supported', 'contradicted', 'unknown')
             and isinstance(feedback.get('evidence'), str)
             and bool(feedback['evidence'].strip()) and len(feedback['evidence']) <= 600
             and available and feedback.get('execution_id') == last_action['execution_id'])
    if not valid and not ('last_action_feedback' in value and feedback is None and not available):
        warnings.append('missing_invalid_or_unassociated_last_action_feedback')
        feedback = ({'execution_id': last_action['execution_id'], 'assessment': 'unknown',
                     'evidence': 'Model feedback missing, invalid or unassociated.'}
                    if available else None)
    # A missing expectation cannot receive a positive/negative visual verdict.
    if available and last_action.get('model_expectation') is None and feedback is not None:
        feedback = dict(feedback, assessment='unknown', evidence='No valid prior model expectation.')
        warnings.append('prior_expectation_unavailable')
    value['last_action_feedback'] = deepcopy(feedback)
    return value, warnings


class ExecutionFeedback:
    """Episode-local association of one actual dispatch with its next observation.

    Observation confirmations are separate events, keeping raw history append-only.
    An attempt ID disambiguates an episode restarted at step zero in the same run.
    """
    def __init__(self, run_timestamp, episode, event_log):
        self.run_timestamp, self.episode = run_timestamp, str(episode)
        self.attempt_id = uuid.uuid4().hex
        self.event_log = event_log
        self.observation_id = None
        self.observation_step = None
        self.confirmed_execution_id = None
        self.dispatched_steps = set()
        self.latest_execution_id = None

    def observe(self, episode, step):
        # Call only after RGB acquisition/preparation succeeds for this episode.
        if str(episode) != self.episode:
            self.observation_id, self.observation_step = None, None
            self.confirmed_execution_id = None
            return
        self.observation_id = '{}:{}:{}:obs:{}'.format(
            self.run_timestamp, self.episode, self.attempt_id, step)
        self.observation_step = step
        self.confirmed_execution_id = (self.latest_execution_id
                                       if step > 0 and step - 1 in self.dispatched_steps
                                       else None)
        self.event_log(dict(episode_id=self.episode, step=step, phase='observation_acquired',
                            episode_attempt_id=self.attempt_id, observation_id=self.observation_id,
                            previous_execution_id=self.confirmed_execution_id))

    def context(self, history, step):
        unknown = lambda reason: {'availability': 'unknown', 'reason': reason}
        if self.observation_id is None or self.observation_step != step:
            return unknown('current_observation_unconfirmed')
        if step == 0:
            return {'availability': 'none', 'reason': 'first_observation'}
        if not history or len(history) != step:
            return unknown('execution_records_missing_duplicate_or_discontinuous')
        if (any(not isinstance(r, dict) or type(r.get('step')) is not int for r in history)
                or [r['step'] for r in history] != list(range(step))):
            return unknown('execution_records_missing_duplicate_or_discontinuous')
        record = history[-1]
        if (record.get('execution_id') != self.confirmed_execution_id
                or record.get('execution_id') is None
                or record.get('episode_attempt_id') != self.attempt_id
                or record.get('run_timestamp') != self.run_timestamp
                or record.get('episode_id') != self.episode
                or record.get('observation_id') != '{}:{}:{}:obs:{}'.format(
                    self.run_timestamp, self.episode, self.attempt_id, step - 1)
                or not isinstance(record.get('action'), dict)
                or record.get('execution_status') != 'environment_step_returned'):
            return unknown('latest_execution_not_reliably_associated')
        result = dict(availability='available', execution_id=record['execution_id'],
                      source_observation_id=record['observation_id'],
                      current_observation_id=self.observation_id,
                      model_expectation=record.get('model_expectation'),
                      program_record={key: deepcopy(record.get(key)) for key in (
                          'step', 'selected_waypoint', 'action', 'execution_status',
                          'position_before', 'position_after', 'heading_before', 'heading_after',
                          'collision')})
        result['program_record']['net_displacement_m'] = None
        result['program_record']['heading_change_rad'] = None
        try:
            before, after = record['position_before'], record['position_after']
            if len(before) == len(after) == 3 and all(math.isfinite(float(x)) for x in [*before, *after]):
                result['program_record']['net_displacement_m'] = math.sqrt(
                    sum((float(a) - float(b)) ** 2 for a, b in zip(after, before)))
            a, b = float(record['heading_after']), float(record['heading_before'])
            if math.isfinite(a) and math.isfinite(b):
                result['program_record']['heading_change_rad'] = (a - b + math.pi) % (2 * math.pi) - math.pi
        except (KeyError, TypeError, ValueError, OverflowError):
            pass
        return result

    def execute(self, envs, actions, record, expectation, history):
        step = record['step']
        if self.observation_step != step or self.observation_id is None or step in self.dispatched_steps:
            raise JointError('Unconfirmed or already dispatched joint observation')
        self.dispatched_steps.add(step)
        self.latest_execution_id = None
        record = deepcopy(record)
        record.update(run_timestamp=self.run_timestamp, episode_attempt_id=self.attempt_id,
                      execution_id='{}:action'.format(self.observation_id),
                      observation_id=self.observation_id, model_expectation=expectation,
                      action=deepcopy(actions[0]))
        try:
            outputs = envs.step(actions)
        except Exception as error:
            try:
                self.event_log(dict(episode_id=self.episode, step=step, phase='execution_error',
                                    record=record, execution_status='unknown', error_type=type(error).__name__))
            except Exception:
                pass  # Preserve the original environment exception even if logging fails.
            raise
        record.update(execution_status='environment_step_returned', position_after=None,
                      heading_after=None)
        try:
            after = envs.call_at(0, 'get_agent_info', {})
            record.update(position_after=deepcopy(after.get('position')),
                          heading_after=deepcopy(after.get('heading')))
        except Exception as error:
            history.append(record)
            try:
                self.event_log(dict(episode_id=self.episode, step=step, phase='execution',
                                    record=deepcopy(record), pose_error=type(error).__name__))
            except Exception:
                pass  # Preserve the original pose exception even if logging fails.
            raise
        history.append(record)
        self.latest_execution_id = record['execution_id']
        self.event_log(dict(episode_id=self.episode, step=step, phase='execution', record=deepcopy(record)))
        return outputs


def apply_updates(state, updates):
    updated = deepcopy(state)
    by_id = {stage['id']: stage for stage in updated['navigation_stages']}
    changes = []
    for update in updates:
        stage = by_id[update['stage_id']]
        changes.append({'stage_id': stage['id'], 'previous_status': stage['status'],
                        'status': update['status'], 'evidence': update['evidence']})
        stage['status'], stage['evidence'] = update['status'], update['evidence']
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
    string, boolean = {'type': 'string'}, {'type': 'boolean'}
    if phase == 'initialize':
        schema = object_schema({
            'visual_goal': string,
            'global_goal': object_schema({
                'destination': string, 'visual_target': {'type': 'array', 'items': string},
                'completion_condition': string}),
            'navigation_stages': {'type': 'array', 'items': object_schema({
                'id': {'type': 'integer'}, 'objective': string,
                'visual_cues': {'type': 'array', 'items': string}})},
            'ambiguities': {'type': 'array', 'items': string}})
    elif phase == 'decision':
        ids = [stage['id'] for stage in payload['navigation_state']['navigation_stages']]
        waypoints = [str(candidate['id']) for candidate in payload['candidates']]
        force_move = payload['force_move']
        common = {
            'progress_updates': {'type': 'array', 'items': object_schema({
                'stage_id': {'type': 'integer', 'enum': ids},
                'status': {'type': 'string', 'enum': ['pending', 'uncertain', 'done']},
                'evidence': string})},
            'current_objective': string, 'reason': string,
            'next_action_expectation': {'type': ['string', 'null']},
            'last_action_feedback': {'anyOf': [{'type': 'null'}, object_schema({
                'execution_id': string,
                'assessment': {'type': 'string', 'enum': ['supported', 'contradicted', 'unknown']},
                'evidence': string})]}}
        move = object_schema(dict(common, next_waypoint={'type': 'string', 'enum': waypoints},
                                  stop_requested={'type': 'boolean', 'enum': [False]}))
        stop = object_schema(dict(common, next_waypoint={'type': 'null'},
                                  stop_requested={'type': 'boolean', 'enum': [True]}))
        schema = move if force_move else {'anyOf': [move, stop]}
    elif phase == 'confirm':
        schema = object_schema({'confirm_stop': boolean, 'reason': string})
    elif phase == 'goal_verification':
        schema = object_schema({'status': {'type': 'string', 'enum': ['DONE', 'NOT_DONE']},
                                'evidence': string})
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
                event['observation_id'] = payload.get('current_observation_id')
                event['last_action'] = deepcopy(payload.get('last_action'))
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
        try:
            return self.request('initialize', {'instruction': instruction}, None,
                                lambda result: parse_instruction(instruction, result), episode, 0)
        except APITimeoutError as error:
            state = parse_instruction(instruction, {
                'visual_goal': instruction,
                'global_goal': {'destination': instruction, 'visual_target': [],
                                'completion_condition': instruction},
                'navigation_stages': [{'id': 0, 'objective': instruction, 'visual_cues': []}],
                'ambiguities': ['Initialization timed out; original instruction has not been parsed.']})
            state['initialization_timeout_recovery'] = True
            self.event_log({'episode_id': str(episode), 'step': 0,
                            'phase': 'initialization_timeout_recovery',
                            'error_type': type(error).__name__, 'reason': str(error), 'state': state})
            return state

    def decide(self, state, history, candidates, images, movement, loop, episode, step, force_move=False, last_action=None, observation_id=None):
        ordered = sorted(candidates, key=int)
        payload = {'instruction': state['instruction'], 'global_goal': state['global_goal'], 'navigation_stages': state['navigation_stages'], 'navigation_state': state, 'history': history,
                   'relative_movements': movement, 'candidates': [dict(id=x, **candidates[x]) for x in ordered],
                   'image_mapping': [{'image': i + 1, 'waypoint': x} for i, x in enumerate(ordered)],
                   'loop_evidence': loop, 'force_move': force_move,
                   'current_observation_id': observation_id, 'last_action': deepcopy(last_action)}
        def validate(result):
            validate_decision(result, state, candidates, force_move)
            normalized, warnings = normalize_feedback(result, last_action)
            if warnings:
                self.event_log(dict(episode_id=str(episode), step=step, phase='feedback_validation',
                                    observation_id=observation_id, warnings=warnings))
            return normalized

        return self.request('decision', payload, [images[x] for x in ordered],
                            validate, episode, step,
                            prompt_key='decision_loop' if loop is not None else 'decision')

    def verify_goal(self, state, candidates, images, episode, step):
        ordered = sorted(candidates, key=int)
        payload = {
            'visual_goal': state['visual_goal'],
            'image_mapping': [{'image': i + 1, 'waypoint': x} for i, x in enumerate(ordered)]
        }

        def validate(value):
            if value.get('status') not in ('DONE', 'NOT_DONE'):
                raise ValueError('status must be DONE or NOT_DONE')
            if not isinstance(value.get('evidence'), str) or not value['evidence'].strip():
                raise ValueError('verification evidence is required')
            return value

        return self.request('goal_verification', payload, [images[x] for x in ordered],
                            validate, episode, step, max_attempts=1)

    def decide_with_stop(self, state, history, candidates, images, movement, loop, episode, step,
                         set_stage, last_action=None, observation_id=None):
        set_stage('joint_decision')
        decision = self.decide(state, history, candidates, images, movement, loop, episode, step,
                               last_action=last_action, observation_id=observation_id)
        state, changes = apply_updates(state, decision['progress_updates'])
        self.event_log(dict(episode_id=str(episode), step=step, phase='decision_result',
                            decision=decision, changes=changes))

        # Only uncertainty about the final stage (or an explicit stop request)
        # triggers the independent final-goal verifier. Intermediate-stage
        # uncertainty remains part of ordinary navigation progress tracking.
        final_stage = max(state['navigation_stages'], key=lambda item: item['id'])
        verify_required = final_stage['status'] in ('uncertain', 'done') or decision['stop_requested']
        if not verify_required:
            return state, decision, changes, False

        set_stage('joint_goal_verification')
        verification = self.verify_goal(state, candidates, images, episode, step)
        self.event_log(dict(episode_id=str(episode), step=step, phase='goal_verification_result',
                            result=verification, visual_goal=state['visual_goal']))
        if verification['status'] == 'DONE':
            self.event_log(dict(episode_id=str(episode), step=step, phase='stop_result',
                                accepted=True, reason='goal_verified'))
            return state, decision, changes, True

        if not decision['stop_requested']:
            # Verification used the current panorama without moving. If the
            # goal is not yet reached, execute the waypoint chosen by the
            # ordinary decision from this same observation.
            self.event_log(dict(episode_id=str(episode), step=step, phase='stop_result',
                                accepted=False, reason='goal_not_yet_reached'))
            return state, decision, changes, False

        # The decision requested a stop but independent visual verification
        # rejected it. Obtain a fresh movement decision; never execute a null waypoint.
        set_stage('joint_decision_after_goal_rejection')
        decision = self.decide(state, history, candidates, images, movement, loop,
                               episode, step, force_move=True,
                               last_action=last_action, observation_id=observation_id)
        state, more_changes = apply_updates(state, decision['progress_updates'])
        changes += more_changes
        self.event_log(dict(episode_id=str(episode), step=step, phase='decision_result',
                            decision=decision, changes=more_changes,
                            after_goal_verification_rejection=True))
        return state, decision, changes, False
