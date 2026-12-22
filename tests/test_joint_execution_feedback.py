"""Execution feedback association and real trainer dispatch tests, without Habitat."""
import ast
from copy import deepcopy
import os
from pathlib import Path
from types import SimpleNamespace
import unittest

import test_joint_navigation as fixtures

joint = fixtures.joint
ROOT = Path(__file__).resolve().parents[1]


class FakeEnv:
    def __init__(self, error=None, pose_error=None):
        self.calls = []
        self.error, self.pose_error = error, pose_error
        self.pose = {'position': [1., 0., 0.], 'heading': 0.25}

    def step(self, actions):
        self.calls.append(deepcopy(actions))
        if self.error:
            raise self.error
        return [({'positions': [[0, 0, 0], [1, 0, 0]], 'collisions': [False]},
                 0, False, {'steps_taken': 1})]

    def call_at(self, index, name, args):
        if name == 'get_agent_info':
            if self.pose_error:
                raise self.pose_error
            return self.pose

    def current_episodes(self):
        return [SimpleNamespace(episode_id='7')]


class FeedbackTests(unittest.TestCase):
    def setUp(self):
        self.fixture = fixtures.JointTests()
        self.fixture.setUp()
        self.events, self.history = [], []
        self.tracker = joint.ExecutionFeedback('run', 7, self.events.append)
        self.tracker.observe(7, 0)
        self.env = FakeEnv()
        self.actions = [{'action': {'action': 4, 'action_args': {'angle': 1., 'distance': 2.}}}]
        self.record = dict(episode_id='7', step=0, selected_waypoint='3',
                           position_before=[0., 0., 0.], heading_before=0.,
                           observation_ref='images/7/0', collision=None,
                           state_updates=[], decision_reason='exit')

    def execute(self, expectation='The next view may show the pool room.'):
        return self.tracker.execute(self.env, self.actions, self.record, expectation, self.history)

    def associated(self):
        self.execute()
        self.tracker.observe(7, 1)
        return self.tracker.context(self.history, 1)

    def nav(self, responses):
        client = fixtures.FakeClient(responses)
        return joint.JointNavigator(client, self.events.append,
                                    {'decision': 'normal', 'decision_loop': 'loop',
                                     'goal_verification': 'verify'}), client

    def decide_stop(self, nav, context=None):
        f = self.fixture
        return nav.decide_with_stop(f.state, self.history, f.candidates, f.images,
                                    [], None, 7, self.tracker.observation_step, lambda _: None,
                                    last_action=context or self.tracker.context(self.history, 0),
                                    observation_id=self.tracker.observation_id)

    def test_first_frame_and_attempt_scope(self):
        self.assertEqual(self.tracker.context([], 0)['availability'], 'none')
        other = joint.ExecutionFeedback('run', 7, self.events.append)
        other.observe(7, 0)
        self.assertNotEqual(self.tracker.observation_id, other.observation_id)
        self.tracker.observe(8, 0)
        self.assertEqual(self.tracker.context([], 0)['availability'], 'unknown')

    def test_execution_requires_next_rgb_confirmation(self):
        self.execute()
        self.assertEqual(self.tracker.context(self.history, 1)['availability'], 'unknown')
        self.tracker.observe(7, 1)
        context = self.tracker.context(self.history, 1)
        self.assertEqual(context['availability'], 'available')
        self.assertEqual(context['model_expectation'], 'The next view may show the pool room.')
        self.assertEqual(context['program_record']['action'], self.actions[0])
        self.assertEqual(context['program_record']['net_displacement_m'], 1.)
        self.assertEqual(context['program_record']['collision'], None)
        self.assertAlmostEqual(context['program_record']['heading_change_rad'], .25)
        self.assertEqual(len(self.env.calls), 1)
        self.assertEqual(self.record['step'], 0)
        self.assertNotIn('execution_id', self.record)
        self.env.pose['position'][0] = 99.
        self.assertEqual(self.history[0]['position_after'], [1., 0., 0.])

    def test_missing_duplicate_discontinuous_and_wrong_scope_unknown(self):
        self.associated()
        for history in ([], self.history * 2, [dict(self.history[0], step=1)],
                        [dict(self.history[0], step=False)],
                        [dict(self.history[0], run_timestamp='old')],
                        [dict(self.history[0], episode_id='8')],
                        [dict(self.history[0], episode_attempt_id='old')],
                        [dict(self.history[0], execution_id='old')],
                        [dict(self.history[0], observation_id='old')],
                        [dict(self.history[0], execution_status='unknown')],
                        [dict(self.history[0], action=None)]):
            with self.subTest(history=history):
                self.assertEqual(self.tracker.context(history, 1)['availability'], 'unknown')
        # A valid earlier record must never substitute for a missing latest action.
        self.tracker.observe(7, 2)
        self.assertEqual(self.tracker.context(self.history, 2)['availability'], 'unknown')

    def test_duplicate_dispatch_rejected(self):
        self.execute()
        with self.assertRaises(joint.JointError):
            self.execute()
        self.assertEqual(len(self.env.calls), 1)
        self.assertEqual(len(self.history), 1)

    def test_environment_exception_propagates_without_fake_record(self):
        error = RuntimeError('environment failed')
        self.env.error = error
        with self.assertRaises(RuntimeError) as caught:
            self.execute()
        self.assertIs(caught.exception, error)
        self.assertEqual(self.history, [])
        self.assertEqual(self.events[-1]['execution_status'], 'unknown')
        self.assertNotIn('position_after', self.events[-1]['record'])
        self.tracker.observe(7, 1)
        self.assertEqual(self.tracker.context(self.history, 1)['availability'], 'unknown')

    def test_pose_exception_propagates_and_records_only_known_execution(self):
        error = RuntimeError('pose unavailable')
        self.env.pose_error = error
        with self.assertRaises(RuntimeError) as caught:
            self.execute()
        self.assertIs(caught.exception, error)
        self.assertEqual(self.history[0]['execution_status'], 'environment_step_returned')
        self.assertIsNone(self.history[0]['position_after'])
        self.assertIsNone(self.history[0]['heading_after'])
        self.tracker.observe(7, 1)
        self.assertEqual(self.tracker.context(self.history, 1)['availability'], 'unknown')

    def test_logging_exception_does_not_mask_environment_or_pose_error(self):
        def broken_log(_):
            raise ValueError('log failed')
        for attr in ('error', 'pose_error'):
            tracker = joint.ExecutionFeedback('run', 7, lambda _: None)
            tracker.observe(7, 0)
            tracker.event_log = broken_log
            error = RuntimeError(attr)
            env = FakeEnv(**{attr: error})
            with self.assertRaises(RuntimeError) as caught:
                tracker.execute(env, self.actions, self.record, None, [])
            self.assertIs(caught.exception, error)

    def test_feedback_normalization_never_claims_supported_on_invalid(self):
        context = self.associated()
        f = self.fixture
        valid = dict(execution_id=context['execution_id'], assessment='supported', evidence='Pool visible.')
        for feedback in (None, {}, dict(valid, execution_id='old'), dict(valid, assessment='yes'),
                         dict(valid, evidence=''), dict(valid, extra=True)):
            value, warnings = joint.normalize_feedback(dict(f.move, last_action_feedback=feedback,
                                                             next_action_expectation=23), context)
            self.assertEqual(value['last_action_feedback']['assessment'], 'unknown')
            self.assertIsNone(value['next_action_expectation'])
            self.assertTrue(warnings)
        value, warnings = joint.normalize_feedback(f.move, context)
        self.assertEqual(value['last_action_feedback']['assessment'], 'unknown')
        self.assertTrue(warnings)
        value, _ = joint.normalize_feedback(dict(f.move, last_action_feedback=valid),
                                            dict(context, model_expectation=None))
        self.assertEqual(value['last_action_feedback']['assessment'], 'unknown')
        value, _ = joint.normalize_feedback(dict(f.move, last_action_feedback=valid), {'availability': 'unknown'})
        self.assertIsNone(value['last_action_feedback'])
        value, warnings = joint.normalize_feedback(dict(f.move, last_action_feedback=valid,
                                                        next_action_expectation='Exit may be closer.'), context)
        self.assertEqual(value['last_action_feedback'], valid)
        self.assertFalse(warnings)

    def test_format_retry_keeps_context_and_executes_once(self):
        f = self.fixture
        move = dict(f.move, next_action_expectation='Pool may become visible.', last_action_feedback=None)
        nav, client = self.nav(['invalid JSON', move])
        _, decision, _, stop = self.decide_stop(nav)
        self.assertFalse(stop)
        self.assertEqual(client.inputs[0][1], client.inputs[1][1])
        self.assertEqual(self.history, [])
        self.tracker.execute(self.env, self.actions, self.record, decision['next_action_expectation'], self.history)
        self.assertEqual(len(self.history), 1)
        self.assertEqual(len(self.env.calls), 1)
        self.assertEqual(self.history[0]['model_expectation'], 'Pool may become visible.')

    def test_verifier_done_truncates_proposed_move(self):
        f = self.fixture
        move = dict(f.move, next_action_expectation='Approach chairs.', last_action_feedback=None,
                    progress_updates=[dict(stage_id=1, status='uncertain', evidence='Chairs nearby.')])
        nav, _ = self.nav([move, dict(status='DONE', evidence='Chairs nearby.')])
        _, decision, _, stop = self.decide_stop(nav)
        self.trainer_dispatch(stop, decision)
        self.assertEqual(self.history, [])
        self.assertEqual(self.env.calls, [])
        self.assertEqual(self.tracker.dispatched_steps, set())

    def test_uncertain_not_done_executes_original_expectation(self):
        f = self.fixture
        move = dict(f.move, next_action_expectation='Approach chairs.', last_action_feedback=None,
                    progress_updates=[dict(stage_id=1, status='uncertain', evidence='Chairs nearby.')])
        nav, client = self.nav([move, dict(status='NOT_DONE', evidence='Chairs distant.')])
        _, decision, _, stop = self.decide_stop(nav)
        self.trainer_dispatch(stop, decision)
        self.assertEqual(len(client.inputs), 2)
        self.assertEqual(len(self.env.calls), 1)
        self.assertEqual(self.history[0]['model_expectation'], 'Approach chairs.')

    def test_rejected_stop_preserves_observation_and_binds_final_move(self):
        f = self.fixture
        context = self.associated()
        before = deepcopy(self.history)
        feedback = dict(execution_id=context['execution_id'], assessment='unknown', evidence='Unclear.')
        stop = dict(f.move, stop_requested=True, next_waypoint=None, progress_updates=[],
                    next_action_expectation='Must not bind this.', last_action_feedback=feedback)
        move = dict(f.move, progress_updates=[], next_action_expectation='Doorway may be closer.',
                    last_action_feedback=feedback)
        nav, client = self.nav([stop, dict(status='NOT_DONE', evidence='Too far.'), move])
        _, decision, _, stopped = self.decide_stop(nav, context)
        self.assertFalse(stopped)
        for index in (0, 2):
            self.assertEqual(client.inputs[index][1]['last_action'], context)
            self.assertEqual(client.inputs[index][1]['current_observation_id'], self.tracker.observation_id)
            self.assertEqual(client.inputs[index][2], ['view0', 'view3'])
        self.assertEqual(self.history, before)
        record = dict(self.record, step=1)
        self.tracker.execute(self.env, self.actions, record, decision['next_action_expectation'], self.history)
        self.assertEqual(self.history[-1]['model_expectation'], 'Doorway may be closer.')
        self.assertEqual(len(self.history), 2)

    def test_history_loop_and_stage_state_preserved_and_image_mapping_unchanged(self):
        context = self.associated()
        f = self.fixture
        before = deepcopy((self.history, f.state, f.candidates, f.images, context))
        loop = joint.loop_evidence({'matched_step': 0}, self.history)
        nav, client = self.nav([dict(f.move, progress_updates=[], last_action_feedback={
            'execution_id': context['execution_id'], 'assessment': 'contradicted', 'evidence': 'Wall visible.'},
            next_action_expectation=None)])
        state, decision, changes, stopped = nav.decide_with_stop(
            f.state, self.history, f.candidates, f.images, [], loop, 7, 1, lambda _: None,
            last_action=context, observation_id=self.tracker.observation_id)
        self.assertEqual(before, (self.history, f.state, f.candidates, f.images, context))
        self.assertEqual(state, f.state)
        self.assertEqual(changes, [])
        self.assertEqual(client.inputs[0][1]['history'], self.history)
        self.assertEqual(client.inputs[0][1]['loop_evidence']['records'], self.history)
        self.assertEqual(client.inputs[0][1]['image_mapping'], [{'image': 1, 'waypoint': '0'}, {'image': 2, 'waypoint': '3'}])
        self.assertEqual(client.inputs[0][2], ['view0', 'view3'])
        self.assertEqual(client.inputs[0][0], 'loop')

    def test_new_schema_and_core_validation_stay_strict(self):
        f = self.fixture
        schema = joint.response_schema('decision', {'navigation_state': f.state,
                  'candidates': [dict(id='0'), dict(id='3')], 'force_move': True})['json_schema']['schema']
        for name in ('next_action_expectation', 'last_action_feedback'):
            self.assertIn(name, schema['required'])
        nav, client = self.nav([dict(f.move, next_waypoint='8')] * 2)
        with self.assertRaises(joint.JointError):
            self.decide_stop(nav)
        self.assertEqual(self.history, [])
        self.assertEqual(len(client.inputs), 2)

    def trainer_dispatch(self, stop, decision, acquisition_error=None):
        """Run the actual trainer movement block, without importing Habitat."""
        tree = ast.parse((ROOT / 'vlnce_baselines/common/base_il_trainer_llm.py').read_text())
        block = next(node for node in ast.walk(tree) if isinstance(node, ast.If)
                     and isinstance(node.test, ast.UnaryOp)
                     and isinstance(node.test.op, ast.Not)
                     and isinstance(node.test.operand, ast.Name)
                     and node.test.operand.id == 'stop_flag'
                     and any(isinstance(n, ast.Assign) and any(isinstance(t, ast.Name)
                             and t.id == 'env_actions' for t in n.targets) for n in node.body))
        def generate_input(*args):
            self.assertEqual(self.tracker.context(self.history, 1)['availability'], 'unknown')
            if acquisition_error:
                raise acquisition_error
            return 'instruction', ['new RGB']
        ns = dict(stop_flag=stop, envs=self.env, current_step=0, joint_mode=True,
                  radius_dict={'3': 1.}, distance_dict={'3': 2.}, next_vp='3',
                  nav_logger=SimpleNamespace(info=lambda *_: None), ep='7', thought='exit', changes=[],
                  current_position=[0., 0., 0.], current_heading=0., config=SimpleNamespace(ARTIFACT_DIR='unchanged'),
                  os=os, joint_execution_feedback=self.tracker, joint_history=self.history, decision=decision,
                  observe_dict={'3': 'current'}, fallback_event=None, dones=[False], max_step_length=30,
                  self=SimpleNamespace(generate_input=generate_input))
        exec(compile(ast.Module(body=[block], type_ignores=[]), '<trainer dispatch>', 'exec'), ns)
        return ns

    def test_actual_trainer_execution_confirms_only_after_rgb(self):
        decision = dict(self.fixture.move, next_action_expectation='Exit may be closer.')
        ns = self.trainer_dispatch(False, decision)
        self.assertEqual(ns['current_step'], 1)
        self.assertEqual(self.history[0]['action'], self.actions[0])
        self.assertEqual(self.tracker.context(self.history, 1)['availability'], 'available')

    def test_rgb_acquisition_failure_does_not_confirm_next_observation(self):
        error = RuntimeError('RGB unavailable')
        with self.assertRaises(RuntimeError) as caught:
            self.trainer_dispatch(False, dict(self.fixture.move, next_action_expectation=None), error)
        self.assertIs(caught.exception, error)
        self.assertEqual(len(self.env.calls), 1)
        self.assertEqual(len(self.history), 1)
        self.assertEqual(self.tracker.context(self.history, 1)['availability'], 'unknown')

    def test_mapper_initialization_and_verifier_unchanged_from_common_commit(self):
        import subprocess
        trainer_path = 'vlnce_baselines/common/base_il_trainer_llm.py'
        old = ast.parse(subprocess.check_output(['git', 'show', '4f022435:' + trainer_path], cwd=ROOT, text=True))
        new = ast.parse((ROOT / trainer_path).read_text())
        # Angle helpers and the full view-generation method are untouched.
        old_functions = {n.name: ast.dump(n) for n in ast.walk(old) if isinstance(n, ast.FunctionDef)}
        new_functions = {n.name: ast.dump(n) for n in ast.walk(new) if isinstance(n, ast.FunctionDef)}
        checked = []
        for name in old_functions:
            if 'angle' in name or name.startswith('generate_input'):
                self.assertEqual(new_functions[name], old_functions[name], name)
                checked.append(name)
        self.assertTrue(checked)
        prompt_path = 'vlnce_baselines/common/navigator/prompts.py'
        old_prompts = {}
        exec(subprocess.check_output(['git', 'show', '4f022435:' + prompt_path], cwd=ROOT, text=True), old_prompts)
        self.assertEqual(fixtures.prompts.JOINT_PARSE, old_prompts['JOINT_PARSE'])
        self.assertEqual(fixtures.prompts.JOINT_GOAL_VERIFICATION, old_prompts['JOINT_GOAL_VERIFICATION'])


if __name__ == '__main__':
    unittest.main()
