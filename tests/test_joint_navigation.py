"""Joint mode validation and request sequencing without Habitat or Ollama."""
import importlib.util
import json
import math
from pathlib import Path
import unittest

path = Path(__file__).resolve().parents[1] / 'vlnce_baselines/common/navigator/joint.py'
spec = importlib.util.spec_from_file_location('joint', path)
joint = importlib.util.module_from_spec(spec)
spec.loader.exec_module(joint)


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

    def test_predictor_mapping_all_bins(self):
        views = {str(i): {'rgb': i} for i in range(12)}
        for i in range(120):
            angle = 2 * math.pi - math.radians(3 * i)
            candidates, images = joint.joint_waypoints([angle], [1.25], views)
            self.assertEqual(images['0'], (-((i + 5) // 10)) % 12)
            self.assertEqual(candidates['0']['angle'], angle)
        self.assertEqual(joint.sensor_view('rgb'), '0')
        self.assertEqual(joint.sensor_view('rgb_330.0'), '11')
        self.assertEqual(joint.sensor_view('depth_30.0'), '1')

    def test_overlapping_candidates_keep_actions_and_share_images(self):
        views = {str(i): {'rgb': i} for i in range(12)}
        angles = list(map(math.radians, [183, 66, 48, 33, 18]))
        distances = [1.25, .75, 1., .75, 2.75]
        candidates, images = joint.joint_waypoints(angles, distances, views)
        self.assertEqual(list(images.values()), [6, 2, 2, 1, 1])
        self.assertEqual([c['distance'] for c in candidates.values()], distances)
        self.assertEqual(candidates['0']['turn_deg'], -177)
        self.assertEqual(candidates['4']['direction'], 'left')
        client = FakeClient([self.move])
        nav = joint.JointNavigator(client, lambda e: None, {'decision': 'prompt'})
        decision = nav.decide(self.state, [], candidates, images, [], None, 40, 5)
        _, payload, pixels, fmt = client.inputs[0]
        self.assertEqual(pixels, [6, 2, 1])
        self.assertEqual([m['image'] for m in payload['image_mapping']], [1, 2, 2, 3, 3])
        self.assertEqual(fmt['json_schema']['schema']['anyOf'][0]['properties']['next_waypoint']['enum'],
                         ['0', '1', '2', '3', '4'])
        self.assertEqual(candidates[decision['next_waypoint']]['angle'], angles[3])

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


if __name__ == '__main__':
    unittest.main()
