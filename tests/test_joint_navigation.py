"""Joint navigation parsing, decision, loop recovery and stop-flow tests."""
import importlib.util
import json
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
        self.instruction = 'Leave the sauna, enter the pool room, and stop near the lounge chairs.'
        self.parsed = {
            'global_goal': {
                'destination': 'the area near the lounge chairs at the pool',
                'visual_target': ['lounge chairs', 'swimming pool'],
                'completion_condition': 'the surroundings and route support arrival near the lounge chairs'
            },
            'navigation_stages': [
                {'id': 0, 'objective': 'exit the sauna toward the pool room',
                 'visual_cues': ['exit', 'doorway', 'pool visible beyond the opening']},
                {'id': 1, 'objective': 'enter the pool room and approach the lounge chairs',
                 'visual_cues': ['swimming pool', 'lounge chairs']}
            ],
            'ambiguities': []
        }
        self.state = joint.parse_instruction(self.instruction, self.parsed)
        self.candidates = {'0': {'angle': 0., 'distance': 1.}, '3': {'angle': 1., 'distance': 2.}}
        self.images = {'0': 'view0', '3': 'view3'}
        self.move = {
            'progress_updates': [{'stage_id': 0, 'status': 'done', 'evidence': 'pool room visible beyond the exit'}],
            'current_objective': 'move through the exit toward the pool',
            'next_waypoint': '3', 'stop_requested': False, 'reason': 'candidate 3 shows the accessible exit'
        }

    def test_json_parser(self):
        fenced = chr(96) * 3 + 'json' + chr(10) + '{"value": 1}' + chr(10) + chr(96) * 3
        self.assertEqual(joint.json_object(fenced), {'value': 1})
        with self.assertRaises(ValueError):
            joint.json_object('text {"value": 1}')

    def test_global_goal_and_ordered_stages_are_parsed(self):
        self.assertEqual(self.state['global_goal'], self.parsed['global_goal'])
        self.assertEqual(len(self.state['navigation_stages']), 2)
        self.assertEqual(self.state['navigation_stages'][0]['status'], 'pending')
        self.assertEqual(self.state['navigation_stages'][1]['visual_cues'], ['swimming pool', 'lounge chairs'])
        self.assertEqual(self.state['ambiguities'], [])

    def test_invalid_parse_is_rejected(self):
        with self.assertRaises(ValueError):
            joint.parse_instruction(self.instruction, dict(self.parsed, navigation_stages=[]))
        invalid = dict(self.parsed)
        invalid['navigation_stages'] = [dict(self.parsed['navigation_stages'][0], id=0),
                                        dict(self.parsed['navigation_stages'][1], id=0)]
        with self.assertRaises(ValueError):
            joint.parse_instruction(self.instruction, invalid)
        invalid = dict(self.parsed)
        invalid['global_goal'] = dict(self.parsed['global_goal'], destination='')
        with self.assertRaises(ValueError):
            joint.parse_instruction(self.instruction, invalid)

    def test_stage_updates_are_isolated_and_revisable(self):
        updated, changes = joint.apply_updates(self.state, self.move['progress_updates'])
        corrected, _ = joint.apply_updates(updated, [
            {'stage_id': 0, 'status': 'uncertain', 'evidence': 'current view does not confirm crossing'}
        ])
        self.assertEqual(self.state['navigation_stages'][0]['status'], 'pending')
        self.assertEqual(updated['navigation_stages'][0]['status'], 'done')
        self.assertEqual(corrected['navigation_stages'][0]['status'], 'uncertain')
        self.assertEqual(changes[0]['stage_id'], 0)

    def test_decision_schema_and_validation(self):
        payload = {'navigation_state': self.state,
                   'candidates': [{'id': '0'}, {'id': '3'}], 'force_move': True}
        schema = joint.response_schema('decision', payload)['json_schema']['schema']
        self.assertEqual(schema['properties']['progress_updates']['items']['properties']['stage_id']['enum'], [0, 1])
        self.assertEqual(schema['properties']['next_waypoint']['enum'], ['0', '3'])
        self.assertEqual(schema['properties']['stop_requested']['enum'], [False])
        self.assertTrue(joint.validate_decision(self.move, self.state, self.candidates))
        with self.assertRaises(ValueError):
            joint.validate_decision(dict(self.move, next_waypoint='8'), self.state, self.candidates)
        with self.assertRaises(ValueError):
            joint.validate_decision(dict(self.move, progress_updates=[
                {'task_id': 0, 'status': 'done', 'evidence': 'old schema'}
            ]), self.state, self.candidates)

    def test_decision_payload_contains_global_goal_and_navigation_state(self):
        client = FakeClient([self.move])
        nav = joint.JointNavigator(client, lambda event: None, {'decision': 'normal'})
        nav.decide(self.state, [], self.candidates, self.images, [], None, 7, 0)
        _, payload, images, schema = client.inputs[0]
        self.assertEqual(payload['global_goal'], self.state['global_goal'])
        self.assertEqual(payload['navigation_stages'], self.state['navigation_stages'])
        self.assertEqual(payload['navigation_state'], self.state)
        self.assertEqual(images, ['view0', 'view3'])
        self.assertEqual(payload['image_mapping'], [
            {'image': 1, 'waypoint': '0'}, {'image': 2, 'waypoint': '3'}
        ])
        self.assertEqual(schema['json_schema']['name'], 'joint_decision')

    def test_loop_prompt_is_distinct_and_receives_recovery_evidence(self):
        history = [
            {'step': 2, 'selected_waypoint': '0', 'navigation_thought': 'continue forward',
             'position_after': [1, 2, 3], 'execution_status': 'environment_step_returned'},
            {'step': 3, 'selected_waypoint': '3', 'navigation_thought': 'turn right',
             'position_after': [1, 2, 3], 'execution_status': 'environment_step_returned'}
        ]
        evidence = joint.loop_evidence({'matched_step': 2, 'matched_heading': 0.0}, history)
        client = FakeClient([self.move])
        nav = joint.JointNavigator(client, lambda event: None,
                                   {'decision': 'normal prompt', 'decision_loop': 'recovery prompt'})
        nav.decide(self.state, history, self.candidates, self.images, [], evidence, 7, 4)
        system, payload, images, _ = client.inputs[0]
        self.assertEqual(system, 'recovery prompt')
        self.assertEqual(payload['loop_evidence'], evidence)
        self.assertEqual(payload['global_goal'], self.state['global_goal'])
        self.assertEqual(images, ['view0', 'view3'])
        self.assertIn('Diagnose the loop', prompts.JOINT_LOOP_DECISION)
        self.assertNotEqual(prompts.JOINT_LOOP_DECISION, prompts.JOINT_DECISION)
        self.assertIn('loop_evidence.match', prompts.JOINT_LOOP_DECISION)

    def test_missing_loop_history_is_explicit(self):
        evidence = joint.loop_evidence({'matched_step': 5}, [])
        self.assertFalse(evidence['history_available'])
        self.assertEqual(evidence['records'], [])

    def test_stop_confirmation_uses_global_goal(self):
        client = FakeClient([{'confirm_stop': True, 'reason': 'goal-area landmarks and route agree'}])
        nav = joint.JointNavigator(client, lambda event: None, {'confirm': 'confirm prompt'})
        result = nav.confirm(self.state, [], self.candidates, self.images, 7, 5)
        self.assertTrue(result['confirm_stop'])
        payload = client.inputs[0][1]
        self.assertEqual(payload['global_goal'], self.state['global_goal'])
        self.assertEqual(payload['navigation_stages'], self.state['navigation_stages'])
        self.assertNotIn('final_stop_requirement', payload)

    def test_force_move_rejects_stop(self):
        stop = {'progress_updates': [], 'current_objective': 'continue toward goal',
                'next_waypoint': None, 'stop_requested': True, 'reason': 'uncertain'}
        with self.assertRaises(ValueError):
            joint.validate_decision(stop, self.state, self.candidates, force_move=True)

    def test_stop_flow_keeps_confirmation_and_step_threshold(self):
        stop = dict(self.move, progress_updates=[], next_waypoint=None, stop_requested=True)
        confirm = {'confirm_stop': True, 'reason': 'goal area reached'}
        events, stages = [], []
        client = FakeClient([stop, confirm])
        nav = joint.JointNavigator(client, events.append, {'decision': 'normal', 'confirm': 'confirm'})
        state, decision, changes, stopped = nav.decide_with_stop(
            self.state, [], self.candidates, self.images, [], None, 7, 2, stages.append)
        self.assertTrue(stopped)
        self.assertEqual([call[0] for call in client.inputs], ['normal', 'confirm'])
        self.assertEqual(client.inputs[1][1]['global_goal'], self.state['global_goal'])
        self.assertEqual(stages, ['joint_decision', 'joint_stop_confirm'])

        events, stages = [], []
        client = FakeClient([stop])
        nav = joint.JointNavigator(client, events.append, {'decision': 'normal'})
        _, _, _, stopped = nav.decide_with_stop(
            self.state, [], self.candidates, self.images, [], None, 7, 6, stages.append)
        self.assertTrue(stopped)
        self.assertEqual(len(client.inputs), 1)
        self.assertEqual(events[-1]['reason'], 'step_threshold')

    def test_actual_prompt_bindings_and_loop_prompt_are_wired(self):
        client = FakeClient([self.parsed, self.move, self.move])
        nav = joint.JointNavigator(client, lambda event: None, {
            'initialize': prompts.JOINT_PARSE, 'decision': prompts.JOINT_DECISION,
            'decision_loop': prompts.JOINT_LOOP_DECISION
        })
        state = nav.initialize(self.instruction, 7)
        evidence = joint.loop_evidence({'matched_step': 0}, [])
        nav.decide(state, [], self.candidates, self.images, [], None, 7, 0)
        nav.decide(state, [], self.candidates, self.images, [], evidence, 7, 1)
        self.assertEqual([entry[0] for entry in client.inputs], [
            prompts.JOINT_PARSE, prompts.JOINT_DECISION, prompts.JOINT_LOOP_DECISION
        ])
        self.assertEqual(client.inputs[0][1], {'instruction': self.instruction})
        self.assertIsNone(client.inputs[0][2])
        self.assertEqual(client.inputs[1][3]['json_schema']['name'], 'joint_decision')
        self.assertEqual(client.inputs[2][3]['json_schema']['name'], 'joint_decision')


if __name__ == '__main__':
    unittest.main()
