"""Joint mode validation and request sequencing without Habitat or Ollama."""
import importlib.util
import json
import math
import ast
import subprocess

import numpy as np
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / 'vlnce_baselines/common/navigator/joint.py'
spec = importlib.util.spec_from_file_location('joint', path)
joint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(joint)
prompt_path = path.parent / 'prompts.py'
prompt_spec = importlib.util.spec_from_file_location('joint_prompts', prompt_path)
prompts = importlib.util.module_from_spec(prompt_spec)
prompt_spec.loader.exec_module(prompts)


class FakeClient:
    def __init__(self, responses):
        self.responses = iter(responses)
        self.request_stats = []
        self.last_attempt_count = 1
        self.inputs = []

    def gpt_infer(self, system, user, images=None, response_format=None):
        self.inputs.append((system, json.loads(user), images, response_format))
        response = next(self.responses)
        self.request_stats.append({'elapsed_seconds': 1, 'total_tokens': 5})
        return response if isinstance(response, str) else json.dumps(response)


class JointTests(unittest.TestCase):
    def setUp(self):
        self.instruction = 'Pass the sofa. Turn right. Stop by table.'
        self.parsed = {'tasks': [{'id': 0, 'source': 'Pass the sofa.', 'objective': 'pass the sofa'},
                                 {'id': 1, 'source': 'Turn right.', 'objective': 'turn right after sofa'},
                                 {'id': 2, 'source': 'Stop by table.', 'objective': 'stop by table'}],
                       'final_stop_requirement': 'Stop by table.'}
        self.state = joint.parse_instruction(self.instruction, self.parsed)
        self.candidates = {'0': {'angle': 0., 'distance': 1.}, '3': {'angle': 1., 'distance': 2.}}
        self.images = {'0': 'view0', '3': 'view3'}
        self.move = {'progress_updates': [{'task_id': 0, 'status': 'done', 'evidence': 'passed'}],
                     'current_objective': 'turn', 'next_waypoint': '3', 'stop_requested': False, 'reason': 'right'}

    def test_fenced_json_is_accepted_and_extra_prose_rejected(self):
        self.assertEqual(joint.json_object('```json\n{"value": 1}\n```'), {"value": 1})
        with self.assertRaises(ValueError):
            joint.json_object('text {"value": 1}')

    def test_instruction_coverage_and_untraceable_span(self):
        self.assertEqual(self.state['instruction'], self.instruction)
        self.assertEqual(self.state['tasks'][0]['status'], 'pending')
        partial = dict(self.parsed, tasks=self.parsed['tasks'][:1])
        state = joint.parse_instruction(self.instruction, partial)
        self.assertEqual(state['uncovered_instruction_tokens'], ['Turn', 'right.'])
        self.assertEqual(state['instruction'], self.instruction)
        separate = dict(self.parsed, tasks=self.parsed['tasks'][:2])
        self.assertEqual(joint.parse_instruction(self.instruction, separate)['uncovered_instruction_tokens'], [])
        with self.assertRaises(ValueError):
            joint.parse_instruction(self.instruction, dict(self.parsed, final_stop_requirement='invented'))
        with self.assertRaises(ValueError):
            joint.parse_instruction(self.instruction, dict(self.parsed, tasks=[dict(self.parsed['tasks'][0], source='invented')]))

    def test_separate_stop_requirement_counts_toward_coverage(self):
        parsed = dict(self.parsed, tasks=self.parsed['tasks'][:2])
        state = joint.parse_instruction(self.instruction, parsed)
        self.assertEqual(state['final_stop_requirement'], 'Stop by table.')
        self.assertEqual(len(state['tasks']), 2)

    def test_updates_are_isolated_and_can_be_corrected(self):
        updated, changes = joint.apply_updates(self.state, self.move['progress_updates'])
        corrected, _ = joint.apply_updates(updated, [{'task_id': 0, 'status': 'uncertain', 'evidence': 'contradiction'}])
        self.assertEqual(self.state['tasks'][0]['status'], 'pending')
        self.assertEqual(corrected['tasks'][0]['status'], 'uncertain')
        self.assertEqual(changes[0]['previous_status'], 'pending')

    def test_invalid_json_and_waypoint_then_bounded_failure(self):
        for responses in (['not json', self.move], [dict(self.move, next_waypoint='5'), self.move]):
            events = []
            client = FakeClient(responses)
            nav = joint.JointNavigator(client, events.append, {'decision': 'prompt'})
            value = nav.decide(self.state, [], self.candidates, self.images, [], None, 7, 0)
            self.assertEqual(value['next_waypoint'], '3')
            self.assertEqual([x['success'] for x in events], [False, True])
            self.assertEqual(client.inputs[-1][2], ['view0', 'view3'])
        client = FakeClient(['bad', 'bad'])
        nav = joint.JointNavigator(client, lambda e: None, {'decision': 'prompt'})
        with self.assertRaises(joint.JointError):
            nav.decide(self.state, [], self.candidates, self.images, [], None, 7, 0)

    def test_confirmation_and_rejected_stop_requires_new_move(self):
        events = []
        client = FakeClient([{'confirm_stop': True, 'reason': 'visible'}, {'confirm_stop': False, 'reason': 'unclear'}])
        nav = joint.JointNavigator(client, events.append, {'confirm': 'prompt'})
        self.assertTrue(nav.confirm(self.state, [], self.candidates, self.images, 7, 1)['confirm_stop'])
        self.assertFalse(nav.confirm(self.state, [], self.candidates, self.images, 7, 1)['confirm_stop'])
        with self.assertRaises(ValueError):
            joint.validate_decision(dict(self.move, stop_requested=True), self.state, self.candidates, force_move=True)

    def test_real_smoke_execution_records_follow_decisions(self):
        root = Path(__file__).resolve().parents[1]
        files = list((root / 'logs/experiment_artifacts/VL-joint-smoke-episode7-v2').glob('*/joint_events.jsonl'))
        if not files:
            self.skipTest('Local smoke results unavailable')
        events = [json.loads(line) for line in files[0].read_text().splitlines()]
        decisions = {event['step']: event['decision'] for event in events if event['phase'] == 'decision_result'}
        executions = [event['record'] for event in events if event['phase'] == 'execution']
        self.assertTrue(executions)
        for record in executions:
            self.assertEqual(record['selected_waypoint'], str(decisions[record['step']]['next_waypoint']))
            self.assertEqual(record['execution_status'], 'environment_step_returned')
            self.assertEqual(len(record['position_before']), 3)
            self.assertEqual(len(record['position_after']), 3)

    def test_legacy_mapping_boundaries_and_candidate_overwrite(self):
        root = Path(__file__).resolve().parents[1]
        current = (root / 'vlnce_baselines/common/base_il_trainer_llm.py').read_text()
        reference = subprocess.check_output(
            ['git', 'show', '9c92ad7:vlnce_baselines/common/base_il_trainer_llm.py'],
            cwd=str(root), text=True)

        def load_mapping(source):
            module = ast.parse(source)
            trainer = next(node for node in module.body if isinstance(node, ast.ClassDef)
                           and node.name == 'BaseVLNCETrainerLLM')
            function = next(node for node in trainer.body if isinstance(node, ast.FunctionDef)
                            and node.name == 'construct_image_dicts')
            isolated = ast.Module(body=[function], type_ignores=[])
            scope = {'np': np}
            exec(compile(isolated, '<mapping>', 'exec'), scope)
            return scope['construct_image_dicts']

        actual, legacy = load_mapping(current), load_mapping(reference)
        images = {str(i): {'rgb': 'rgb{}'.format(i), 'depth': 'depth{}'.format(i)}
                  for i in range(12)}
        for degrees, expected in [(0, '0'), (3, '1'), (15, '1'), (30, '1'),
                                  (33, '2'), (330, '11'), (333, '0'), (360, '0')]:
            # Values passed to the real implementation decide floating-point boundaries.
            angle = math.radians(degrees)
            result = actual(None, [1.0], [[angle]], images)
            self.assertEqual(result, legacy(None, [1.0], [[angle]], images))
            self.assertEqual(list(result[0]), [expected])
            self.assertEqual(result[0][next(iter(result[0]))],
                             images[next(iter(result[0]))])
        angles = [math.radians(3), math.radians(18)]
        image_map, radii, distances = actual(None, [0.5, 2.0], [angles], images)
        self.assertEqual(list(image_map), ['1'])
        self.assertEqual(radii['1'], angles[1])
        self.assertEqual(distances['1'], 2.0)
        self.assertEqual(image_map['1']['rgb'], 'rgb1')

        # Both execution modes share the same construction and observation calls.
        tree = ast.parse(current)
        eval_method = next(node for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)
                           and node.name == '_eval_llm')
        constructs = [node for node in ast.walk(eval_method) if isinstance(node, ast.Call)
                      and isinstance(node.func, ast.Attribute)
                      and node.func.attr == 'construct_image_dicts']
        observations = [node for node in ast.walk(eval_method) if isinstance(node, ast.Call)
                        and isinstance(node.func, ast.Attribute)
                        and node.func.attr == 'observe_environment']
        self.assertEqual((len(constructs), len(observations)), (1, 1))
        parents = {child: parent for parent in ast.walk(eval_method)
                   for child in ast.iter_child_nodes(parent)}
        for call in constructs + observations:
            node = call
            while node in parents:
                node = parents[node]
                if isinstance(node, ast.If):
                    self.assertNotIn('joint_mode', ast.dump(node.test))
        candidates = {key: {'angle': float(radii[key]), 'distance': float(distances[key])}
                      for key in radii.keys() & distances.keys() & image_map.keys()}
        self.assertEqual(set(candidates), set(image_map))
        self.assertEqual(candidates['1']['angle'], angles[1])

    def test_legacy_decision_image_mapping(self):
        client = FakeClient([self.move])
        nav = joint.JointNavigator(client, lambda event: None, {'decision': 'prompt'})
        nav.decide(self.state, [], self.candidates, self.images, [], None, 40, 5)
        _, payload, pixels, fmt = client.inputs[0]
        self.assertNotIn('geometry', payload)
        self.assertEqual(pixels, ['view0', 'view3'])
        self.assertEqual(payload['image_mapping'],
                         [{'image': 1, 'waypoint': '0'}, {'image': 2, 'waypoint': '3'}])
        self.assertEqual(fmt['json_schema']['schema']['anyOf'][0]['properties']['next_waypoint']['enum'],
                         ['0', '3'])

    def test_dynamic_schema(self):
        payload = {'task_state': self.state, 'candidates': [{'id': '3'}], 'force_move': True}
        schema = joint.response_schema('decision', payload)['json_schema']['schema']
        self.assertEqual(schema['properties']['next_waypoint']['enum'], ['3'])
        self.assertEqual(schema['properties']['stop_requested']['enum'], [False])
        self.assertEqual(schema['properties']['progress_updates']['items']['properties']['task_id']['enum'], [0, 1, 2])
        payload['force_move'] = False
        self.assertEqual(len(joint.response_schema('decision', payload)['json_schema']['schema']['anyOf']), 2)

    def test_loop_evidence_and_duplicate_updates(self):
        self.assertFalse(joint.loop_evidence({'matched_step': 2}, [])['history_available'])
        history = [{'step': 2, 'position_after': [1, 2, 3], 'execution_status': 'environment_step_returned'}]
        self.assertEqual(joint.loop_evidence({'matched_step': 2}, history)['records'], history)
        with self.assertRaises(ValueError):
            joint.validate_decision(dict(self.move, progress_updates=self.move['progress_updates'] * 2), self.state, self.candidates)

    def test_decision_prompt_switch_and_loop_inputs(self):
        history = [{'step': 2, 'selected_waypoint': '0', 'position_after': [1, 2, 3],
                    'observation_ref': 'images/2', 'execution_status': 'environment_step_returned'}]
        evidence = joint.loop_evidence({'matched_step': 2, 'distance': 0.2}, history)
        events = []
        client = FakeClient([self.move, self.move, self.move])
        nav = joint.JointNavigator(client, events.append,
                                   {'decision': 'normal prompt', 'decision_loop': 'loop prompt'})
        for loop in (None, evidence, joint.loop_evidence({'matched_step': 1}, [])):
            before = len(client.inputs)
            nav.decide(self.state, history, self.candidates, self.images,
                       ['relative movement'], loop, 7, 3)
            self.assertEqual(len(client.inputs) - before, 1)
        self.assertEqual([item[0] for item in client.inputs],
                         ['normal prompt', 'loop prompt', 'loop prompt'])
        payload = client.inputs[1][1]
        self.assertEqual(payload['instruction'], self.instruction)
        self.assertEqual(payload['task_state'], self.state)
        self.assertEqual(payload['history'], history)
        self.assertEqual(payload['loop_evidence'], evidence)
        self.assertEqual(payload['relative_movements'], ['relative movement'])
        self.assertEqual(payload['image_mapping'],
                         [{'image': 1, 'waypoint': '0'}, {'image': 2, 'waypoint': '3'}])
        self.assertEqual(client.inputs[1][2], ['view0', 'view3'])
        self.assertFalse(client.inputs[2][1]['loop_evidence']['history_available'])
        self.assertEqual([event['prompt'] for event in events],
                         ['decision', 'decision_loop', 'decision_loop'])

    def test_actual_prompts_with_schema_and_images(self):
        events = []
        client = FakeClient([self.parsed, self.move, self.move])
        nav = joint.JointNavigator(client, events.append,
            {'initialize': prompts.JOINT_PARSE, 'decision': prompts.JOINT_DECISION,
             'decision_loop': prompts.JOINT_LOOP_DECISION})
        state = nav.initialize(self.instruction, 7)
        evidence = joint.loop_evidence({'matched_step': 0}, [])
        nav.decide(state, [], self.candidates, self.images, [], None, 7, 0)
        nav.decide(state, [], self.candidates, self.images, [], evidence, 7, 1)
        self.assertEqual([entry[0] for entry in client.inputs],
                         [prompts.JOINT_PARSE, prompts.JOINT_DECISION, prompts.JOINT_LOOP_DECISION])
        self.assertEqual(client.inputs[0][1], {'instruction': self.instruction})
        self.assertIsNone(client.inputs[0][2])
        for _, payload, images, schema in client.inputs[1:]:
            self.assertEqual(images, ['view0', 'view3'])
            self.assertEqual([entry['id'] for entry in payload['candidates']], ['0', '3'])
            self.assertEqual(schema['json_schema']['name'], 'joint_decision')
        self.assertIn('not historical images you can see', prompts.JOINT_LOOP_DECISION)

    def test_loop_prompt_allows_stop_and_force_move_uses_same_prompt(self):
        stop = dict(self.move, next_waypoint=None, stop_requested=True)
        client = FakeClient([stop, self.move])
        nav = joint.JointNavigator(client, lambda event: None,
                                   {'decision': 'normal', 'decision_loop': 'loop'})
        loop = {'match': {'matched_step': 0}, 'history_available': False, 'records': []}
        self.assertTrue(nav.decide(self.state, [], self.candidates, self.images, [], loop, 7, 1)['stop_requested'])
        self.assertFalse(nav.decide(self.state, [], self.candidates, self.images, [], loop, 7, 1,
                                    force_move=True)['stop_requested'])
        self.assertEqual([item[0] for item in client.inputs], ['loop', 'loop'])
        self.assertTrue(client.inputs[1][1]['force_move'])

    def test_stop_flow_call_counts_and_records(self):
        stop = dict(self.move, next_waypoint=None, stop_requested=True)
        loop = {'match': {'matched_step': 0}, 'history_available': False, 'records': []}
        cases = [
            (2, None, [self.move], False, ['normal'], None),
            (2, None, [stop, {'confirm_stop': True, 'reason': 'target visible'}],
             True, ['normal', 'confirm'], True),
            (2, loop, [stop, {'confirm_stop': False, 'reason': 'uncertain'}, self.move],
             False, ['loop', 'confirm', 'loop'], False),
            (6, None, [stop], True, ['normal'], None),
            (7, loop, [stop], True, ['loop'], None),
        ]
        for step, evidence, responses, accepted, prompts, confirmed in cases:
            with self.subTest(step=step, confirmed=confirmed):
                events, stages = [], []
                client = FakeClient(responses)
                nav = joint.JointNavigator(client, events.append,
                    {'decision': 'normal', 'decision_loop': 'loop', 'confirm': 'confirm'})
                state, decision, changes, stopped = nav.decide_with_stop(
                    self.state, [], self.candidates, self.images, [], evidence, 7, step, stages.append)
                self.assertEqual(stopped, accepted)
                self.assertEqual([item[0] for item in client.inputs], prompts)
                self.assertEqual(len(client.inputs), len(responses))
                confirmation = [item for item in events if item['phase'] == 'stop_confirmation']
                self.assertEqual(len(confirmation), int(confirmed is not None))
                if confirmed is not None:
                    self.assertEqual(confirmation[0]['result']['confirm_stop'], confirmed)
                    payload, images = client.inputs[1][1:3]
                    self.assertEqual(payload['instruction'], self.instruction)
                    self.assertEqual(payload['final_stop_requirement'], 'Stop by table.')
                    self.assertEqual(images, ['view0', 'view3'])
                if confirmed is False:
                    self.assertTrue(client.inputs[-1][1]['force_move'])
                    self.assertEqual(decision['next_waypoint'], '3')
                    self.assertTrue(events[-1]['after_stop_rejection'])
                    self.assertEqual(stages[-1], 'joint_decision_after_stop_rejection')

    def test_invalid_confirmation_leaves_episode_pending(self):
        stop = dict(self.move, next_waypoint=None, stop_requested=True)
        events, stages = [], []
        client = FakeClient([stop, 'invalid'])
        nav = joint.JointNavigator(client, events.append,
                                   {'decision': 'normal', 'confirm': 'confirm'})
        with self.assertRaises(joint.JointError):
            nav.decide_with_stop(self.state, [], self.candidates, self.images, [], None, 7, 2,
                                 stages.append)
        self.assertEqual(len(client.inputs), 2)
        self.assertEqual(stages[-1], 'joint_stop_confirm')
        self.assertFalse(events[-1]['success'])


if __name__ == '__main__':
    unittest.main()
