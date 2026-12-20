import json
import re
import csv
import sys
import os
import time
import warnings
from collections import defaultdict
from typing import Dict, List
from PIL import Image
import numpy as np     
from vlnce_baselines.common.navigator.spatialNavigator import *
import torch
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
import torch.distributed as distr
import torch.multiprocessing as mp
import gzip
import fcntl
from copy import deepcopy

import shutil
import tqdm
from gym import Space
from habitat import Config, logger, make_dataset
from vlnce_baselines.common.episode_resume import (
    load_episode_results, episode_action, valid_metrics, select_episode_ids, completion_status,
    write_experiment_manifest,
)
from vlnce_baselines.common.timeout_fallback import episode_rng, choose_waypoint, append_timeout_history
from vlnce_baselines.common.navigator.joint import JointNavigator, JointError, apply_updates, loop_evidence, joint_waypoints, sensor_view
from vlnce_baselines.common.navigator.prompts import JOINT_PARSE, JOINT_DECISION, JOINT_CONFIRM
from habitat_baselines.common.base_il_trainer import BaseILTrainer
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_baselines.common.environments import get_env_class
from habitat_baselines.common.obs_transformers import (
    apply_obs_transforms_batch,
    apply_obs_transforms_obs_space,
    get_active_obs_transforms,
)
from habitat_baselines.utils.common import batch_obs

from vlnce_baselines.common.env_utils import (
    construct_envs,
    is_slurm_batch_job,
)
from vlnce_baselines.common.utils import *
from vlnce_baselines.common.navigator.clip import *
import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))


from habitat_extensions.measures import NDTW
from fastdtw import fastdtw

from ..utils import get_camera_orientations

with warnings.catch_warnings():
    warnings.filterwarnings("ignore", category=FutureWarning)
    import tensorflow as tf  # noqa: F401

class BaseVLNCETrainerLLM(BaseILTrainer):
    r"""A base trainer for VLN-CE imitation learning."""
    supported_tasks: List[str] = ["VLN-v0"]

    def __init__(self, config=None):
        super().__init__(config)
        self.policy = None
        self.device = (
            torch.device("cuda", self.config.TORCH_GPU_ID)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )
        self.obs_transforms = []
        self.start_epoch = 0
        self.step_id = 0

    def _initialize_policy(
        self,
        config: Config,
        load_from_ckpt: bool,
        observation_space: Space,
        action_space: Space,
    ) -> None:
        policy = baseline_registry.get_policy(self.config.MODEL.policy_name)
        self.policy = policy.from_config(
            config=config,
            observation_space=observation_space,
            action_space=action_space,
        )
        ''' initialize the waypoint predictor here '''
        from waypoint_prediction.TRM_net import BinaryDistPredictor_TRM
        self.waypoint_predictor = BinaryDistPredictor_TRM(device=self.device)
        self.waypoint_predictor.load_state_dict(
            torch.load(
                './waypoint_prediction/checkpoints/check_val_best_avg_wayscore',
                map_location = torch.device('cpu'),
            )['predictor']['state_dict']
        )

        # self.waypoint_predictor.load_state_dict(
        #     torch.load(
        #         './waypoint_prediction/checkpoints/check_cwp_bestdist_hfov90',
        #         map_location = torch.device('cpu'),
        #     )['predictor']['state_dict']
        # )

        for param in self.waypoint_predictor.parameters():
            param.requires_grad = False

  
        self.policy.to(self.device)
        self.waypoint_predictor.to(self.device)
        self.num_recurrent_layers = self.policy.net.num_recurrent_layers

        logger.info("Finished setting up waypoint_predictor.")

    def load_checkpoint(self, checkpoint_path, *args, **kwargs) -> Dict:
        return torch.load(checkpoint_path, *args, **kwargs)

    @staticmethod
    def _pause_envs(
        envs_to_pause,
        envs,
        not_done_masks,
        prev_actions,
        batch,
        rgb_frames=None,
    ):
        if len(envs_to_pause) > 0:
            state_index = list(range(envs.num_envs))
            for idx in reversed(envs_to_pause):
                state_index.pop(idx)
                envs.pause_at(idx)
                
            not_done_masks = not_done_masks[state_index]
            prev_actions = prev_actions[state_index]

            for k, v in batch.items():
                batch[k] = v[state_index]

            if rgb_frames is not None:
                rgb_frames = [rgb_frames[i] for i in state_index]

        return (
            envs,
            not_done_masks,
            prev_actions,
            batch,
            rgb_frames,
        )
        
    def generate_input_without_delete(self, observations, current_step, current_episodes):
        instruction = observations['instruction']['text']
        image_dict = {} 
        rgb_image_dict = {}
        depth_image_dict = {}
        joint_views = self.config.get("NAVIGATION_MODE", "baseline") == "joint"
        rgb_index = 0
        depth_index = 0
        for key in observations.keys():
            image_path = os.path.join(self.config.ARTIFACT_DIR, "images", str(current_episodes), str(current_step)) + os.sep
            if 'rgb' in key:
                image_path += f"{key}.jpg"
                image = Image.fromarray(observations[key], mode="RGB")
                dir_name = os.path.dirname(image_path)
                if not os.path.exists(dir_name):
                    os.makedirs(dir_name)
                image.save(image_path, format="JPEG")
                rgb_image_dict[sensor_view(key) if joint_views else str(rgb_index)] = Image.open(image_path)
                rgb_index += 1
            if 'depth' in key:
                image_path += f"{key}.jpg"
                if observations[key].ndim == 3 and observations[key].shape[-1] == 1:
                    depth_map = observations[key].squeeze(-1)
                depth_img = (255 * (depth_map - np.min(depth_map)) / (np.max(depth_map) - np.min(depth_map))).astype(np.uint8)
                image = Image.fromarray(depth_img)
                dir_name = os.path.dirname(image_path)
                if not os.path.exists(dir_name):
                    os.makedirs(dir_name)
                image.save(image_path)
                depth_image_dict[sensor_view(key) if joint_views else str(depth_index)] = Image.open(image_path)
                depth_index += 1
        for index in rgb_image_dict:
            image_dict[index] = {
                'rgb': rgb_image_dict[index],
                'depth': depth_image_dict[index]
            }
        
        return instruction, image_dict



    def generate_input(self, observations, current_step, current_episodes):
        instruction = observations['instruction']['text']
        image_dict = {} 
        rgb_image_dict = {}
        depth_image_dict = {}
        joint_views = self.config.get("NAVIGATION_MODE", "baseline") == "joint"
        rgb_index = 0
        depth_index = 0
        episode_dir = os.path.join(self.config.ARTIFACT_DIR, "images", str(current_episodes))
        if current_step == 0 and os.path.exists(episode_dir):
            shutil.rmtree(episode_dir)
            os.makedirs(episode_dir)

        for key in observations.keys():
            image_path = f"{episode_dir}/{current_step}/"

            if 'rgb' in key:
                image_path += f"{key}.jpg"
                image = Image.fromarray(observations[key], mode="RGB")
                os.makedirs(os.path.dirname(image_path), exist_ok=True)
                image.save(image_path, format="JPEG")
                print("--------------")
                rgb_image_dict[sensor_view(key) if joint_views else str(rgb_index)] = Image.open(image_path)
                print("--------------")
                rgb_index += 1

            if 'depth' in key:
                image_path += f"{key}.jpg"
                if observations[key].ndim == 3 and observations[key].shape[-1] == 1:
                    depth_map = observations[key].squeeze(-1)
                else:
                    depth_map = observations[key]
                depth_img = (255 * (depth_map - np.min(depth_map)) / (np.max(depth_map) - np.min(depth_map))).astype(np.uint8)
                image = Image.fromarray(depth_img)
                os.makedirs(os.path.dirname(image_path), exist_ok=True)
                image.save(image_path)
                depth_image_dict[sensor_view(key) if joint_views else str(depth_index)] = Image.open(image_path)
                depth_index += 1

        for index in rgb_image_dict:
            image_dict[index] = {
                'rgb': rgb_image_dict[index],
                'depth': depth_image_dict.get(index)
            }

        return instruction, image_dict


    def resolve_completion_status(self, navigator, logger, episode_id, step):
        from openai import APIError, APIConnectionError
        from vlnce_baselines.common.navigator.prompts import COMPLETION_REFORMAT

        response = navigator.completion_response
        status, fields, conflict = completion_status(response)
        event = dict(episode_id=episode_id, step=step, fields=fields,
                     conflict=conflict, initial_status=status)
        if conflict:
            logger.warning("Conflicting completion fields: %s", event)
        if status != "unknown":
            return status
        event["reason"] = "missing_field" if not fields else "unrecognized_last_field"
        started = time.perf_counter()
        try:
            result = navigator.llm.gpt_infer(COMPLETION_REFORMAT["system"],
                                             COMPLETION_REFORMAT["user"].format(response))
            status, reformatted_fields, _ = completion_status(result, allow_unknown=True)
            # Accept one standalone field only, with no surrounding commentary.
            if len(reformatted_fields) != 1 or not re.fullmatch(
                    r"\s*Done_or_Not\s*:\s*(?:done|not|unknown)\s*", result or "", re.I):
                status = "unknown"
            event.update(reformatted=result, status=status,
                         usage=navigator.llm.request_stats[-1])
        except APIError as error:
            event.update(status="unknown", error_type=type(error).__name__, error=str(error))
            if not isinstance(error, APIConnectionError) and getattr(error, "status_code", None) not in (502, 503, 504):
                raise
            if isinstance(error, APIConnectionError) and navigator.llm.local_service_unavailable():
                logger.error("Completion reformat failed; local service unavailable: %s", event)
                raise
        finally:
            event.update(elapsed_seconds=time.perf_counter() - started,
                         attempts=navigator.llm.last_attempt_count)
            logger.warning("Completion reformat: %s", json.dumps(event, ensure_ascii=False))
        return event["status"]

    def construct_image_dicts(self, batch_distance, batch_angles, image_dict):
        waypoint_distances = {}
        waypoint_radius = {}
        waypoint_images = {}
        angles = batch_angles[-1]
        for angle_idx in range(len(angles)):
            angle = angles[angle_idx]
            angle_deg = np.rad2deg(angle)
            if 0 < angle_deg <= 30:
                waypoint_images['1'] = image_dict['1']
                waypoint_distances['1'] = batch_distance[angle_idx]
                waypoint_radius['1'] = angles[angle_idx]
            elif 30 < angle_deg <= 60:
                waypoint_images['2'] = image_dict['2']
                waypoint_distances['2'] = batch_distance[angle_idx]
                waypoint_radius['2'] = angles[angle_idx]
            elif 60 < angle_deg <= 90:
                waypoint_images['3'] = image_dict['3']
                waypoint_distances['3'] = batch_distance[angle_idx]
                waypoint_radius['3'] = angles[angle_idx]
            elif 90 < angle_deg <= 120:
                waypoint_images['4'] = image_dict['4']
                waypoint_distances['4'] = batch_distance[angle_idx]
                waypoint_radius['4'] = angles[angle_idx]
            elif 120 < angle_deg <= 150:
                waypoint_images['5'] = image_dict['5']
                waypoint_distances['5'] = batch_distance[angle_idx]
                waypoint_radius['5'] = angles[angle_idx]
            elif 150 < angle_deg <= 180:
                waypoint_images['6'] = image_dict['6']
                waypoint_distances['6'] = batch_distance[angle_idx]
                waypoint_radius['6'] = angles[angle_idx]
            elif 180 < angle_deg <= 210:
                waypoint_images['7'] = image_dict['7']
                waypoint_distances['7'] = batch_distance[angle_idx]
                waypoint_radius['7'] = angles[angle_idx]
            elif 210 < angle_deg <= 240:
                waypoint_images['8'] = image_dict['8']
                waypoint_distances['8'] = batch_distance[angle_idx]
                waypoint_radius['8'] = angles[angle_idx]
            elif 240 < angle_deg <= 270:
                waypoint_images['9'] = image_dict['9']
                waypoint_distances['9'] = batch_distance[angle_idx]
                waypoint_radius['9'] = angles[angle_idx]
            elif 270 < angle_deg <= 300:
                waypoint_images['10'] = image_dict['10']
                waypoint_distances['10'] = batch_distance[angle_idx]
                waypoint_radius['10'] = angles[angle_idx]
            elif 300 < angle_deg <= 330:
                waypoint_images['11'] = image_dict['11']
                waypoint_distances['11'] = batch_distance[angle_idx]
                waypoint_radius['11'] = angles[angle_idx]
            else:
                waypoint_images['0'] = image_dict['0']  
                waypoint_distances['0'] = batch_distance[angle_idx]
                waypoint_radius['0'] = angles[angle_idx]
                
        return waypoint_images, waypoint_radius, waypoint_distances
    

    def _eval_llm(
        self,
    ) -> None:
        r"""Evaluation.

        Args:
            writer: tensorboard writer object
            checkpoint_index: index of the current checkpoint

        Returns:
            None
        """
        config = self.config.clone()
        config.defrost()
        config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.SHUFFLE = False
        config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS.MAX_SCENE_REPEAT_STEPS = (
            -1
        )
        if len(config.VIDEO_OPTION) > 0:
            config.defrost()
            config.TASK_CONFIG.TASK.MEASUREMENTS.append("TOP_DOWN_MAP_VLNCE")
            config.TASK_CONFIG.TASK.MEASUREMENTS.append("COLLISIONS")
        config.freeze()

        if config.EVAL.SAVE_RESULTS:
            fname = os.path.join(
                config.RESULTS_DIR,
                f"stats_ckpt_{config.TASK_CONFIG.DATASET.SPLIT}.json",
            )
            if os.path.exists(fname):
                print(f"Overwriting existing evaluation results at: {fname}") 
        if self.world_size != 1 or config.NUM_ENVIRONMENTS != 1 or len(config.SIMULATOR_GPU_IDS) != 1:
            raise ValueError("Episode recovery requires one GPU and one environment")
        dataset_config = config.TASK_CONFIG.DATASET.clone()
        dataset_config.defrost()
        dataset_config.EPISODES_ALLOWED = self.traj
        dataset_config.freeze()
        dataset = make_dataset(dataset_config.TYPE, config=dataset_config)
        target_ids = {str(episode.episode_id) for episode in dataset.episodes}
        if len(target_ids) != len(dataset.episodes) or len(target_ids) != 100:
            raise ValueError("Expected 100 unique target episodes in the configured dataset")
        selected_ids = select_episode_ids(config.get("RESUME_EPISODE_IDS", ""), target_ids)
        joint_mode = config.get("NAVIGATION_MODE", "baseline") == "joint"
        fallback_enabled = config.get("TIMEOUT_FALLBACK", False)
        if joint_mode and fallback_enabled:
            raise ValueError("Joint mode does not support timeout fallback; failed episodes remain pending")
        fallback_seed = config.get("TIMEOUT_FALLBACK_SEED", 0)
        from vlnce_baselines.common.navigator.api import (
            model_request_settings, REQUEST_TIMEOUT_SECONDS, MAX_REQUEST_ATTEMPTS,
        )
        iterator_options = config.TASK_CONFIG.ENVIRONMENT.ITERATOR_OPTIONS
        manifest = {
            "schema_version": 1,
            "run_timestamp": config.RUN_TIMESTAMP,
            "experiment_name": config.EXPERIMENT_NAME,
            "git": json.loads(config.GIT_SNAPSHOT_JSON),
            "startup_arguments_redacted": json.loads(config.STARTUP_ARGUMENTS_JSON),
            "config_path": config.EXPERIMENT_CONFIG_PATH,
            "dataset": {
                "type": dataset_config.TYPE, "split": dataset_config.SPLIT,
                "data_path_template": dataset_config.DATA_PATH,
                "episodes_to_load": dataset_config.EPISODES_TO_LOAD,
                "target_episode_ids": [str(episode.episode_id) for episode in dataset.episodes],
                "selected_episode_ids": sorted(selected_ids, key=int),
                "target_order_note": "dataset order; Habitat iterator may group by scene",
                "group_by_scene": iterator_options.get("GROUP_BY_SCENE", None),
                "shuffle": iterator_options.SHUFFLE,
                "max_scene_repeat_steps": iterator_options.MAX_SCENE_REPEAT_STEPS,
            },
            "model": {
                "requested": config.LLM, "resolved_model_digest": None,
                "thinking_enabled_requested": config.THINKING,
                "request_settings": model_request_settings(config.LLM, config.THINKING),
                "server_effective_thinking": None,
                "other_sampling_parameters": "server defaults, not recorded",
            },
            "navigation": {
                "prediction": "first valid; at most two predictions on invalid output",
                "thought_fusion": False, "maximum_steps": 20,
                "completion_reformat": "one logical request if final field missing or invalid",
            },
            "api": {"timeout_seconds_per_attempt": REQUEST_TIMEOUT_SECONDS,
                    "maximum_attempts": MAX_REQUEST_ATTEMPTS, "sdk_retries": 0},
            "fallback": {"enabled": fallback_enabled, "seed": fallback_seed},
            "save_trajectories": bool(config.get("SAVE_TRAJECTORIES", False)),
            "seeds": {"task": config.TASK_CONFIG.SEED},
            "runtime": {"cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "num_environments": config.NUM_ENVIRONMENTS,
                        "simulator_gpu_ids": list(config.SIMULATOR_GPU_IDS)},
            "paths": {"results_dir": os.path.abspath(config.RESULTS_DIR),
                      "artifact_dir": os.path.abspath(config.ARTIFACT_DIR),
                      "running_log": os.path.abspath(os.path.join("logs", "running_log", config.LOG_FILE))},
        }
        manifest["navigation"]["mode"] = "joint" if joint_mode else "baseline"
        if joint_mode:
            manifest["navigation"].update(waypoint_mapping="predictor_nearest_v2", prediction="joint structured decision", completion_reformat=None,
                                          history="full structured episode history", format_attempts=2,
                                          stop_confirmation=False, min_stop_steps=6, loop_recovery="joint decision context")
        # Existing runs of an experiment must use the same navigation mode,
        # including runs that failed before creating their first result.
        experiment_artifacts = os.path.dirname(config.ARTIFACT_DIR)
        if os.path.isdir(experiment_artifacts):
            for previous in os.scandir(experiment_artifacts):
                previous_manifest = os.path.join(previous.path, "run_manifest.json")
                if previous.is_dir() and os.path.isfile(previous_manifest):
                    with open(previous_manifest, encoding="utf-8") as stream:
                        old_manifest = json.load(stream)
                    old_mode = old_manifest.get("navigation", {}).get("mode", "baseline")
                    if old_mode != ("joint" if joint_mode else "baseline"):
                        raise ValueError("Experiment name is already used by another navigation mode")
        manifest_path = write_experiment_manifest(config.ARTIFACT_DIR, manifest)
        logger.info("Experiment manifest: %s", manifest_path)
        results_path = os.path.join(config.RESULTS_DIR, "realtime_stats_rank0.jsonl")
        os.makedirs(config.RESULTS_DIR, exist_ok=True)
        results_lock = open(results_path + ".lock", "a")
        try:
            fcntl.flock(results_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            results_lock.close()
            raise RuntimeError(f"Another evaluation is using {results_path}")
        if os.path.exists(results_path):
            with open(results_path, encoding="utf-8") as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    record_joint = record.get("provenance", {}).get("navigation_mode") == "joint"
                    if record_joint != joint_mode:
                        raise ValueError("Cannot mix baseline and joint results in one experiment")
        restored = load_episode_results(results_path, target_ids)
        mixed_results = False
        if os.path.exists(results_path):
            with open(results_path, encoding="utf-8") as stream:
                mixed_results = mixed_results or any(
                    json.loads(line).get("provenance", {}).get("mode") in ("nothink_timeout_fallback", "think_timeout_fallback")
                    for line in stream if line.strip()
                )
        resume_count = len(restored)
        expected_count = os.environ.get("RETHINK_RESUME_COUNT")
        if expected_count is not None and int(expected_count) != resume_count:
            raise ValueError(f"Expected {expected_count} records in {results_path}, got {resume_count}")
        pending_selected = selected_ids - set(restored)
        if not pending_selected:
            logger.info('No pending selected episodes; no simulator started')
            return
        envs = construct_envs(
            config, get_env_class(config.ENV_NAME),
            auto_reset_done=False,
            episodes_allowed=[ep.episode_id for ep in dataset.episodes
                              if str(ep.episode_id) in pending_selected]
        ) 

        self._eval_envs = envs
        envs.number_of_episodes = [100] # set the number of episodes
        dataset_length = sum(envs.number_of_episodes) 
        print('local rank:', self.local_rank, '|', 'dataset length:', dataset_length)

        obs_transforms = get_active_obs_transforms(config) 
        observation_space = apply_obs_transforms_obs_space(
            envs.observation_spaces[0], obs_transforms
        )
        self._initialize_policy(
            config,
            load_from_ckpt=False,
            observation_space=observation_space,
            action_space=envs.action_spaces[0],
        )
        self.policy.eval() 
        self.waypoint_predictor.eval()
        observations = envs.reset()
        stats_episodes = {int(k): v for k, v in restored.items()}
        expected = os.environ.get("RETHINK_EXPECT_NEXT")
        needs_refresh = False
        timed_out = set()
        visited = set()
        from openai import APIError, APIConnectionError, APITimeoutError

        current_step = 0
        instruction, images_list = self.generate_input_without_delete(observations[-1], current_step, envs.current_episodes()[0].episode_id)


        observations = extract_instruction_tokens(
            observations, self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID
        ) 
        batch = batch_obs(observations, self.device) 
        batch = apply_obs_transforms_batch(batch, obs_transforms) 

        not_done_masks = torch.zeros(
            envs.num_envs, 1, dtype=torch.uint8, device=self.device
        ) 

        rgb_frames = [[] for _ in range(envs.num_envs)]
        if len(config.VIDEO_OPTION) > 0:
            os.makedirs(config.VIDEO_DIR, exist_ok=True)

        if config.EVAL.EPISODE_COUNT == -1:
            episodes_to_eval = sum(envs.number_of_episodes)
        else:
            episodes_to_eval = min(
                config.EVAL.EPISODE_COUNT, sum(envs.number_of_episodes)
            )

        pbar = tqdm.tqdm(total=episodes_to_eval, initial=resume_count) if config.use_pbar else None
        log_str = (
            " [Episodes evaluated: {evaluated}/{total}]"
            " [Time elapsed (s): {time}]"
        )
        start_time = time.time()

        log_dir = os.path.join(config.ARTIFACT_DIR, "nav_log")
        os.makedirs(log_dir, exist_ok=True) 

        stats_episode_id = envs.current_episodes()[0].episode_id
        run_tag = f"{stats_episode_id}_{config.RUN_TIMESTAMP}"
        log_file = os.path.join(log_dir, f"navigator_log_{run_tag}.log")
        import logging
        logging.basicConfig(
            format='%(asctime)s - %(filename)s/%(funcName)s[line:%(lineno)d] - %(levelname)s: %(message)s',
            datefmt="%Y-%m-%d %H:%M:%S",
            level=os.environ.get("LOGLEVEL", "INFO").upper(),
            stream=sys.stdout,
            filemode="a"
        )
        nav_logger = logging.getLogger("vln_logger")
        nav_logger.setLevel(os.environ.get("LOGLEVEL", "INFO").upper())
        nav_handler = logging.FileHandler(log_file, mode="x", encoding="utf-8")
        nav_handler.setFormatter(logging.Formatter("%(asctime)s | %(message)s"))
        nav_logger.addHandler(nav_handler)
        
        dataset_name = "R2R"
        cache_dir = os.path.join(config.ARTIFACT_DIR, "cache", dataset_name)
        os.makedirs(cache_dir, exist_ok=True)

        actions_cache_path = os.path.join(cache_dir, "actions_cache.json")
        if os.path.exists(actions_cache_path):
            with open(actions_cache_path, "w", encoding="utf-8") as file:
                json.dump({}, file, ensure_ascii=False, indent=2)
            actions_cache = {}
        else:
            actions_cache = {}
        
        navigator = ReThinkNav(self.device, config.LLM, config.API_KEY, thinking=config.THINKING)

        joint_state = None
        joint_history = []
        def joint_event(event):
            event.update(run_timestamp=config.RUN_TIMESTAMP, timestamp=time.time())
            with open(os.path.join(config.ARTIFACT_DIR, "joint_events.jsonl"), "a", encoding="utf-8") as stream:
                stream.write(json.dumps(event, ensure_ascii=False) + "\n")
        joint_navigator = (JointNavigator(navigator.llm, joint_event,
                           {"initialize": JOINT_PARSE, "decision": JOINT_DECISION, "confirm": JOINT_CONFIRM})
                           if joint_mode else None)

        # Per-step navigation and LLM telemetry.
        os.makedirs("logs", exist_ok=True)
        step_stats_path = os.path.join(
            config.ARTIFACT_DIR, f"step_stats_episode_{run_tag}.csv"
        )
        with open(step_stats_path, "x", newline="", encoding="utf-8") as stats_file:
            csv.writer(stats_file).writerow([
                "episode_id", "step", "step_time_s", "llm_time_s",
                "llm_request_count", "prompt_tokens", "completion_tokens",
                "total_tokens"
            ])

        nav_history = []
        
        score = None
        pred_vp = None
        last_estimation = None
        movements = []
        clip_sim = CLIPSimilarity(image_base_dir=os.path.join(config.ARTIFACT_DIR, "images"))
        error_number = 0
        min_step_length = 6
        fallback_count = 0
        history_timeout_count = 0
        fallback_rng = None
        recovery_streak = 0
        last_recovery_success_count = -1
        fallback_service_stop = False

        def service_allows_recovery():
            nonlocal recovery_streak, last_recovery_success_count, fallback_service_stop
            successes = len(navigator.llm.request_stats)
            if successes > last_recovery_success_count:
                recovery_streak = 0
            recovery_streak += 1
            last_recovery_success_count = successes
            # A responsive HTTP listener does not establish that inference works.
            if navigator.llm.local_service_unavailable() or recovery_streak >= 3:
                fallback_service_stop = True
                return False
            return True

        def log_recovery(event):
            event.update(episode_id=ep, step=current_step, seed=fallback_seed,
                         run_timestamp=config.RUN_TIMESTAMP, timestamp=time.time())
            nav_logger.warning("Timeout recovery: %s", event)
            with open(os.path.join(config.RESULTS_DIR, "timeout_fallback_events_rank0.jsonl"), "a") as stream:
                stream.write(json.dumps(event) + "\n")
        start_episode = envs.current_episodes()[0].episode_id if envs.num_envs > 0 else None
        while envs.num_envs > 0 and (not pending_selected.issubset(visited) or current_step > 0):
            ep = envs.current_episodes()[0].episode_id
            if current_step == 0:
                action = episode_action(ep, target_ids, restored, visited, selected_ids)
                if action == "stop":
                    break
                if action == "skip":
                    observations[0] = envs.reset_at(0)[0]
                    needs_refresh = True
                    continue
                joint_state, joint_history = None, []
                last_estimation, movements, min_step_length = None, [], 6
                nav_history, error_number = [], 0
                score, pred_vp = None, None
                fallback_count = 0
                history_timeout_count = 0
                fallback_rng = episode_rng(fallback_seed, ep) if fallback_enabled else None
            if current_step == 0 and expected and str(ep) != expected:
                raise ValueError(f"Expected {expected}, got {ep}")
            expected = None
            if needs_refresh:
                needs_refresh = False
                instruction, images_list = self.generate_input_without_delete(observations[0], 0, ep)
                prepared = extract_instruction_tokens(deepcopy(observations), self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID)
                batch = apply_obs_transforms_batch(batch_obs(prepared, self.device), obs_transforms)
            step_started_at = time.perf_counter()
            step_id_for_stats = current_step
            step_episode_id_for_stats = envs.current_episodes()[0].episode_id
            llm_stats_start = len(navigator.llm.request_stats)
            current_episodes = envs.current_episodes()
            positions = []; headings = []
            for ob_i in range(len(current_episodes)): 
                agent_state_i = envs.call_at(ob_i,
                        "get_agent_info", {})
                positions.append(agent_state_i['position'])
                headings.append(agent_state_i['heading'])
            # ==========Navigator start==========
            nav_logger.info(f"==================== The current episode id is {current_episodes[0].episode_id} ====================")
            nav_logger.info("Instruction: "+instruction)
            actions, landmarks = "", ""
            match_step_info = []
            match_step_vp = None
            agent_state = envs.call_at(0, "get_agent_info", {})
            current_position = agent_state['position']
            current_heading = agent_state['heading']
            api_stage = "navigation"
            try:
                if joint_mode:
                    if joint_state is None:
                        api_stage = "joint_initialize"
                        joint_state = joint_navigator.initialize(instruction, ep)
                        joint_event(dict(episode_id=str(ep), step=current_step, phase="task_state_initialized", state=joint_state))
                else:
                    if instruction not in actions_cache.keys():
                        api_stage = "get_actions"
                        api_started_at = time.perf_counter()
                        actions = navigator.get_actions(instruction)
                        api_stage = "get_landmarks"
                        api_started_at = time.perf_counter()
                        landmarks = navigator.get_landmarks(actions)
                        actions_cache[instruction] = {"actions": actions, "landmarks": landmarks}
                        with open(actions_cache_path, "w", encoding="utf-8") as f2:
                            json.dump(actions_cache, f2, indent=2)
                    else:
                        actions = actions_cache[instruction]["actions"]
                        landmarks = actions_cache[instruction]["landmarks"]
                    nav_logger.info("Actions: "+actions)
                    nav_logger.info("Landmarks: " + landmarks)
                max_step_length = 20
                nav_logger.info(f"Max step length: {max_step_length}")
                stop_flag = False
                nav_logger.info(f"-------------------- Step {current_step} --------------------")
                with torch.no_grad():
                    cand_rgb, cand_depth, \
                    cand_direction, cand_mask, candidate_lengths, \
                    batch_angles, batch_distances = self.policy.net( 
                        mode = "waypoint",
                        waypoint_predictor = self.waypoint_predictor,
                        observations = batch,
                        in_train = False,
                    )
                nav_logger.info("=========== Get WayPointData =========")

                if joint_mode:
                    candidates, viewpoint_images = joint_waypoints(batch_angles[-1], batch_distances[-1], images_list)
                    radius_dict = {key: item["angle"] for key, item in candidates.items()}
                    distance_dict = {key: item["distance"] for key, item in candidates.items()}
                    joint_event(dict(episode_id=str(ep), step=current_step, phase="waypoints", candidates=candidates))
                else:
                    images_dict, radius_dict, distance_dict = self.construct_image_dicts(batch_distances[-1], batch_angles, images_list)
                nav_logger.info("batch_angles: %s", batch_angles)
                nav_logger.info("batch_distance: %s", batch_distances)
                nav_logger.info("radius_dict: %s", radius_dict)
                nav_logger.info("distance_dict: %s", distance_dict)
                nav_logger.info("========== Get Observation ==========")
                if not joint_mode:
                    observation, observe_dict, viewpoint_images = navigator.observe_environment(nav_logger, current_step, images_dict)
                if fallback_enabled and not (radius_dict.keys() & distance_dict.keys() & observe_dict.keys()):
                    nav_logger.error("No waypoint candidates at episode %s step %s; stopping with episode pending", ep, current_step)
                    raise RuntimeError("No waypoint candidates; episode remains pending")
                nav_logger.info("========== Review History ==========")
                history_traj = (navigator.review_history(nav_logger, nav_history) if len(nav_history) > 0 else "Step 0 start position. ") if not joint_mode else ""
                detect_flag = False

                position_file = os.path.join(cache_dir, f"{current_episodes[0].episode_id}_position.json")
                os.makedirs(os.path.dirname(position_file), exist_ok=True)

                position_history = [] if current_step == 0 else (
                    json.load(open(position_file)) if os.path.exists(position_file) else []
                )
                step_data = {
                    "step": current_step,
                    "position": current_position,
                    "heading": current_heading
                }
                position_history.append(step_data)
                
                fallback_event = None
                try:
                    if joint_mode:
                        api_stage = "joint_decision"

                        if not candidates:
                            raise JointError("No valid waypoint candidates")
                        loop_flag, loop_info = navigator.detect_latest_loop_with_heading(nav_logger, position_history)
                        evidence = loop_evidence(loop_info, joint_history) if loop_flag else None
                        if loop_flag:
                            joint_event(dict(episode_id=str(ep), step=current_step, phase="loop", evidence=evidence))
                        movements = navigator.compute_relative_movements(nav_logger, position_history) if current_step else []
                        decision = joint_navigator.decide(joint_state, joint_history, candidates, viewpoint_images,
                                                          movements, evidence, ep, current_step)
                        joint_state, changes = apply_updates(joint_state, decision["progress_updates"])
                        joint_event(dict(episode_id=str(ep), step=current_step, phase="decision_result", decision=decision, changes=changes))
                        if decision["stop_requested"]:
                            if current_step >= 6:
                                stop_flag = True
                                nav_logger.info("Joint stop accepted (minimum 6 steps reached)")
                            else:
                                api_stage = "joint_decision_before_min_steps"
                                decision = joint_navigator.decide(joint_state, joint_history, candidates, viewpoint_images,
                                                                  movements, evidence, ep, current_step, force_move=True)
                                joint_state, more_changes = apply_updates(joint_state, decision["progress_updates"])
                                changes += more_changes
                                joint_event(dict(episode_id=str(ep), step=current_step, phase="decision_result", decision=decision, changes=more_changes))
                        if not stop_flag:
                            next_vp, thought = str(decision["next_waypoint"]), decision["reason"]
                            position_history[-1].update(score=None, pred_vp=next_vp)
                        with open(position_file, "w") as stream:
                            json.dump(position_history, stream, indent=2)
                    else:
                        if not stop_flag:
                            nav_logger.info("========== Estimate Completion Progress ==========")
                            if current_step != 0:
                                nav_logger.info("========== Compute Relative Movements ==========")
                                movements = navigator.compute_relative_movements(nav_logger, position_history)
                            api_stage = "estimate_completion"
                            api_started_at = time.perf_counter()
                            estimation = navigator.estimate_completion(nav_logger, actions, landmarks, history_traj, observation, last_estimation, movements, viewpoint_images)
                            last_estimation = estimation


                            with open(position_file, "w") as f:
                                json.dump(position_history, f, indent=2)
                    

                            api_stage = "completion_reformat"
                            completion = self.resolve_completion_status(navigator, nav_logger, ep, current_step)
                            if completion == "done" and current_step < 6:
                                min_step_length = 6 if len(actions.splitlines()) <= 4 else 8


                            if completion == "done" and current_step >= min_step_length:
                                stop_flag = True
                                nav_logger.info("Navigation task successfully completed")
                        
                            else:
                                nav_logger.info("========== Detect Loop ==========")
                                loop_flags, loop_info = navigator.detect_latest_loop_with_heading(nav_logger, position_history)
                                nav_logger.info(f"loop_info: {loop_info}")
                                nav_logger.info(f"loop_flags: {loop_flags}")
                                detect_flag = loop_flags

                                if not detect_flag:
                                    api_stage = "move_to_next_vp"
                                    api_started_at = time.perf_counter()
                                    nav_logger.info("========== Next Action Prediction ==========")
                                    predictions, thoughts, break_flag, score, pred_vp = navigator.move_to_next_vp(nav_logger, current_step, instruction, actions, landmarks, history_traj, estimation, observation, observe_dict, viewpoint_images)
                                else:
                                    api_stage = "move_to_next_vp_with_loop"
                                    nav_logger.info("========== Next Action Prediction in Loop ==========")
                                    valid_viewpoints = set(map(str, observe_dict.keys()))
                                    match_step_info, match_step_vp, current_step_id, current_step_score = navigator.compare_matched_visual_similarity(
                                        nav_logger, nav_history, loop_info, position_history, clip_sim, current_episodes[0].episode_id,
                                        current_step, valid_viewpoints
                                    )
                                    api_started_at = time.perf_counter()
                                    predictions, thoughts, break_flag, score, pred_vp = navigator.move_to_next_vp_with_loop(nav_logger, current_step, instruction, actions, landmarks, history_traj, match_step_info, current_step_id, estimation, observation, observe_dict, viewpoint_images)
                        
                                position_history[-1]["score"] = score
                                position_history[-1]["pred_vp"] = pred_vp
                                with open(position_file, "w") as f:
                                    json.dump(position_history, f, indent=2)

                                nav_logger.info("========== Thought ==========")
                                pred_thought = dict(zip(predictions, thoughts))
                        
                                nav_logger.info("========== Test Decision ==========")
                                api_stage = "test_decisions"
                                api_started_at = time.perf_counter()
                                next_vp, thought, error_number = navigator.test_decisions(nav_logger, pred_thought, observation, instruction, error_number, observe_dict)



                except APITimeoutError:
                    if not fallback_enabled or api_stage not in (
                            "estimate_completion", "move_to_next_vp",
                            "move_to_next_vp_with_loop", "test_decisions"):
                        raise
                    elapsed = navigator.llm.last_request_elapsed_seconds
                    if elapsed is None:
                        elapsed = time.perf_counter() - api_started_at
                    if not service_allows_recovery():
                        raise
                    next_vp, valid_candidates = choose_waypoint(
                        fallback_rng, radius_dict, distance_dict, observe_dict)
                    if next_vp is None:
                        nav_logger.warning("No valid waypoint for timeout fallback; episode remains pending")
                        raise
                    thought = "Random valid waypoint selected after LLM timeout."
                    position_history[-1]["score"] = None
                    position_history[-1]["pred_vp"] = next_vp
                    with open(position_file, "w") as f:
                        json.dump(position_history, f, indent=2)
                    fallback_event = dict(kind="random_waypoint", stage=api_stage,
                                          request_elapsed_seconds=elapsed,
                                          candidates=valid_candidates, direction=next_vp,
                                          angle=float(radius_dict[next_vp]),
                                          distance=float(distance_dict[next_vp]))

                if not stop_flag:
                    env_actions = []

                    env_actions = [{
                        'action': {
                            'action': 4,
                            'action_args': {
                                'angle': radius_dict[next_vp],
                                'distance': distance_dict[next_vp],
                            }
                        }
                    }]
                    nav_logger.info(f"The final env action: {env_actions}")
                    outputs = envs.step(env_actions)                 
                    curr_observe = None if joint_mode else observe_dict[next_vp]
                    nav_logger.info("========== save history ==========")
                    if fallback_event is not None:
                        fallback_count += 1
                        log_recovery(fallback_event)
                        nav_history = append_timeout_history(nav_history, current_step, next_vp,
                                                             curr_observe, random_move=True)
                    elif joint_mode:
                        after = envs.call_at(0, "get_agent_info", {})
                        record = dict(episode_id=str(ep), step=current_step, selected_waypoint=next_vp, selected_candidate=candidates[next_vp],
                                      decision_reason=thought, position_before=current_position,
                                      heading_before=current_heading, position_after=after.get("position"),
                                      heading_after=after.get("heading"), action=env_actions[0],
                                      observation_ref=os.path.join(config.ARTIFACT_DIR, "images", str(ep), str(current_step)),
                                      execution_status="environment_step_returned", collision=None, state_updates=changes)
                        joint_history.append(record)
                        joint_event(dict(episode_id=str(ep), step=current_step, phase="execution", record=record))
                    else:
                        api_stage = "save_history"
                        api_started_at = time.perf_counter()
                        try:
                            nav_history = navigator.save_history(nav_logger, current_step, next_vp, thought, curr_observe, nav_history, viewpoint_images)
                        except APITimeoutError:
                            elapsed = navigator.llm.last_request_elapsed_seconds
                            if elapsed is None:
                                elapsed = time.perf_counter() - api_started_at
                            if not fallback_enabled or not service_allows_recovery():
                                raise
                            history_timeout_count += 1
                            log_recovery(dict(kind="post_move_history_timeout", stage=api_stage,
                                              request_elapsed_seconds=elapsed,
                                              direction=next_vp, angle=float(radius_dict[next_vp]),
                                              distance=float(distance_dict[next_vp])))
                            nav_history = append_timeout_history(nav_history, current_step, next_vp,
                                                                 curr_observe, random_move=False)
                
                    observations, _, dones, infos = [list(x) for x in zip(*outputs)]
                    current_step += 1
                    instruction, images_list = self.generate_input(observations[-1],current_step, envs.current_episodes()[0].episode_id)
                    error_number = 0 

                    if current_step == max_step_length:
                        dones[0] = True 
                    if stop_flag:
                        dones[0] = True
                    else:
                        for j, ob in enumerate(observations):
                            envs.call_at(j, 
                                'change_current_path',
                                {'new_path': ob.pop('positions'),
                                'collisions': ob.pop('collisions')}
                            )
                        
                else:
                    dones[0] = True
                
                not_done_masks = torch.tensor(
                    [[0] if done else [1] for done in dones],
                    dtype=torch.uint8, device=self.device)
                
                for i in range(envs.num_envs):

                    if not dones[i]:
                        continue

                    current_step = 0
                    nav_history = []
                    info = infos[i]
                    metric = {}
                    metric['steps_taken'] = info['steps_taken']
                    ep_id = str(envs.current_episodes()[i].episode_id)
                    gt_path = np.array(self.gt_data[ep_id]['locations']).astype(float)
                    if 'current_path' in envs.current_episodes()[i].info.keys():
                        positions_ = np.array(envs.current_episodes()[i].info['current_path']).astype(float)
                        collisions_ = np.array(envs.current_episodes()[i].info['collisions'])
                        assert collisions_.shape[0] == positions_.shape[0] - 1
                    else:
                        positions_ = np.array(dis_to_con(np.array(info['position']['position']))).astype(float)
                    distance = np.array(info['position']['distance']).astype(float)
                    metric['distance_to_goal'] = distance[-1]
                    metric['success'] = 1. if distance[-1] <= 3. else 0.
                    metric['oracle_success'] = 1. if (distance <= 3.).any() else 0.
                    metric['path_length'] = np.linalg.norm(positions_[1:] - positions_[:-1],axis=1).sum()
                    metric['collisions'] = collisions_.mean()
                    gt_length = distance[0]
                    metric['spl'] = metric['success']*gt_length/max(gt_length,metric['path_length'])

                    act_con_path = positions_
                    gt_con_path = np.array(gt_path).astype(float)
                    dtw_distance = fastdtw(act_con_path, gt_con_path, dist=NDTW.euclidean_distance)[0]
                    nDTW = np.exp(-dtw_distance / (len(gt_con_path) * config.TASK_CONFIG.TASK.SUCCESS_DISTANCE))

                    metric['ndtw'] = nDTW
                    if not valid_metrics(metric):
                        raise ValueError(f"Invalid metrics for episode {current_episodes[i].episode_id}")
                    if str(current_episodes[i].episode_id) in restored:
                        raise ValueError(f"Refusing duplicate result for episode {current_episodes[i].episode_id}")


                    if True: 
                        realtime_fname = os.path.join(
                        config.RESULTS_DIR,
                        f"realtime_stats_rank{self.local_rank}.jsonl"
                                        )
                    result_record = {
                        "episode_id": current_episodes[i].episode_id,
                        "metrics": metric,
                        "timestamp": time.time()
                    }
                    if joint_mode:
                        result_record["provenance"] = {"navigation_mode": "joint", "run_timestamp": config.RUN_TIMESTAMP}
                    if fallback_enabled:
                        result_record["provenance"] = dict(
                            mode="think_timeout_fallback" if config.THINKING else "nothink_timeout_fallback", fallback_count=fallback_count,
                            history_timeout_count=history_timeout_count, seed=fallback_seed,
                            run_timestamp=config.RUN_TIMESTAMP)
                        mixed_results = True
                        nav_logger.info("Episode %s timeout fallback count: %s; post-move history timeouts: %s",
                                        ep_id, fallback_count, history_timeout_count)
                    if config.get("SAVE_TRAJECTORIES", False):
                        # Capture the metric path and observed final pose before reset.
                        # Export must not alter navigation or metric calculations.
                        try:
                            from vlnce_baselines.common.analysis.visualization.trajectory import save_episode_trajectory
                            terminal = envs.call_at(i, "get_agent_info", {})["position"]
                            path_source = ("metric_current_path" if "current_path" in envs.current_episodes()[i].info
                                           else "metric_position_measure")
                            save_episode_trajectory(config.ARTIFACT_DIR, ep_id, act_con_path,
                                                    gt_con_path, terminal, metric, path_source)
                        except Exception as exc:
                            nav_logger.warning("Trajectory export failed for episode %s: %s", ep_id, exc)
                    with open(realtime_fname, "a") as f:
                        f.write(json.dumps(result_record) + "\n")
                    if config.get("NAVIGATION_VIDEO_FPS", 0):
                        import subprocess
                        try:
                            subprocess.run([sys.executable, os.path.join(os.path.dirname(__file__), "analysis", "visualization", "trajectory.py"),
                                            "--exp-name", config.EXPERIMENT_NAME, "--episode-id", str(current_episodes[i].episode_id),
                                            "--video", "--fps", str(config.NAVIGATION_VIDEO_FPS)], check=True)
                        except (OSError, subprocess.SubprocessError) as exc:
                            nav_logger.warning("Video export failed for episode %s: %s", current_episodes[i].episode_id, exc)
                    stats_episodes[current_episodes[i].episode_id] = metric
                    restored[str(current_episodes[i].episode_id)] = metric
                        
                    if pending_selected.issubset(visited):
                        if pbar is not None:
                            pbar.update()
                        break
                    observations[i] = envs.reset_at(i)[0]
                    instruction, images_list = self.generate_input_without_delete(observations[i],current_step, envs.current_episodes()[0].episode_id)
                    if config.use_pbar:
                        pbar.update()
                    else:
                        logger.info(
                            log_str.format(
                                evaluated=len(stats_episodes),
                                total=episodes_to_eval,
                                time=round(time.time() - start_time),
                            )
                        )
                if current_step == 0 and pending_selected.issubset(visited):
                    break
                observations = extract_instruction_tokens(
                    observations,
                    self.config.TASK_CONFIG.TASK.INSTRUCTION_SENSOR_UUID,
                )
                batch = batch_obs(observations, self.device)
                batch = apply_obs_transforms_batch(batch, obs_transforms)   
                
                envs_to_pause = []
                next_episodes = envs.current_episodes()

                # A completed episode may occur between two missing ones.  The
                # next loop iteration skips it instead of pausing the worker.

                headings = torch.tensor(headings)
                (
                    envs,
                    not_done_masks,
                    headings,  
                    batch,
                    rgb_frames,
                ) = self._pause_envs(
                    envs_to_pause,
                    envs,
                    not_done_masks,
                    headings,
                    batch,
                    rgb_frames,
                )
                headings = headings.tolist()
            except (APIError, JointError) as error:
                if envs.num_envs != 1 or self.world_size != 1:
                    raise
                status = getattr(error, "status_code", None)
                failure = dict(episode_id=ep, step=current_step, stage=api_stage,
                               error_type=type(error).__name__, status_code=status,
                               reason=str(error), timestamp=time.time())
                nav_logger.warning(f"API failure; episode pending retry: {failure}")
                with open(os.path.join(config.RESULTS_DIR, "api_failures_rank0.jsonl"), "a") as f:
                    f.write(json.dumps(failure, ensure_ascii=False) + "\n")
                timed_out.add(ep)
                if fallback_service_stop or (isinstance(error, APIConnectionError) and navigator.llm.local_service_unavailable()):
                    nav_logger.error("Stopping evaluation: local Ollama is unreachable; incomplete episodes remain pending")
                    break
                if pbar is not None:
                    pbar.update()
                current_step, nav_history, last_estimation, movements = 0, [], None, []
                min_step_length, error_number = 6, 0
                if pending_selected.issubset(visited):
                    break
                observations[0] = envs.reset_at(0)[0]
                needs_refresh = True
                continue
            finally:
                step_requests = navigator.llm.request_stats[llm_stats_start:]
                prompt_values = [
                    item["prompt_tokens"] for item in step_requests
                    if item["prompt_tokens"] is not None
                ]
                completion_values = [
                    item["completion_tokens"] for item in step_requests
                    if item["completion_tokens"] is not None
                ]
                total_values = [
                    item["total_tokens"] for item in step_requests
                    if item["total_tokens"] is not None
                ]
                llm_time_s = sum(
                    item["elapsed_seconds"] for item in step_requests
                )
                with open(step_stats_path, "a", newline="", encoding="utf-8") as stats_file:
                    csv.writer(stats_file).writerow([
                        step_episode_id_for_stats,
                        step_id_for_stats,
                        round(time.perf_counter() - step_started_at, 4),
                        round(llm_time_s, 4),
                        len(step_requests),
                        sum(prompt_values) if prompt_values else "",
                        sum(completion_values) if completion_values else "",
                        sum(total_values) if total_values else "",
                    ])
        envs.close()
        nav_logger.removeHandler(nav_handler)
        nav_handler.close()
        if pbar is not None:
            pbar.close()
        if self.world_size > 1:
            distr.barrier()
        missing = target_ids - set(restored)
        if missing or set(restored) != target_ids:
            logger.warning(f"Incomplete evaluation: {len(restored)} completed, missing {sorted(missing)}, timed out {sorted(timed_out)}. Resume from JSONL.")
            return
        aggregated_stats = {}
        num_episodes = len(stats_episodes)
        for stat_key in next(iter(stats_episodes.values())).keys():
            aggregated_stats[stat_key] = (
                sum(v[stat_key] for v in stats_episodes.values())
                / num_episodes
            )
        total = torch.tensor(num_episodes).cuda()
        if self.world_size > 1:
            dist.reduce(total,dst=0)
        total = total.item()

        if self.world_size > 1:
            logger.info(
                f"rank {self.local_rank}'s {num_episodes}-episode results: {aggregated_stats}")
            for k,v in aggregated_stats.items():
                v = torch.tensor(v*num_episodes).cuda()
                cat_v = gather_list_and_concat(v,self.world_size)
                v = (sum(cat_v)/total).item()
                aggregated_stats[k] = v

        split = config.TASK_CONFIG.DATASET.SPLIT
        result_suffix = ("_think_timeout_fallback" if config.THINKING else "_nothink_timeout_fallback") if mixed_results else ""
        fname = os.path.join(
            config.RESULTS_DIR,
            f"stats_ep_ckpt_{split}_r{self.local_rank}_w{self.world_size}{result_suffix}.json",
        )
        with open(fname, "w") as f:
            json.dump(stats_episodes, f, indent=4)

        if self.local_rank < 1:
            if config.EVAL.SAVE_RESULTS:
                fname = os.path.join(
                    config.RESULTS_DIR,
                    f"stats_ckpt_{split}{result_suffix}.json",
                )
                with open(fname, "w") as f:
                    json.dump(aggregated_stats, f, indent=4)
                if mixed_results:
                    with open(results_path, encoding="utf-8") as stream:
                        provenance = [
                            {"episode_id": record["episode_id"],
                             "source": record.get("provenance", {"mode": "think_baseline" if config.THINKING else "nothink_baseline"})}
                            for record in (json.loads(line) for line in stream if line.strip())
                        ]
                    metadata_path = os.path.join(config.RESULTS_DIR, f"stats_metadata_{split}{result_suffix}.json")
                    with open(metadata_path, "w", encoding="utf-8") as f:
                        json.dump({"evaluation": ("Think" if config.THINKING else "NoThink") + " + Timeout Fallback",
                                   "episode_count": len(provenance), "episodes": provenance}, f, indent=2)

            logger.info("Evaluation mode: %s", (("Think" if config.THINKING else "NoThink") + " + Timeout Fallback") if mixed_results else "baseline")
            logger.info(f"Episodes evaluated: {total}")
            for k, v in aggregated_stats.items():
                logger.info(f"Average episode {k}: {v:.6f}")
        
    def collect_val_traj(self):
        trajectories = defaultdict(list)
        split = self.config.TASK_CONFIG.DATASET.SPLIT
        with gzip.open(
            self.config.TASK_CONFIG.TASK.NDTW.GT_PATH.format(
                split=split)
        ) as f:
            gt_data = json.load(f)
        self.gt_data = gt_data
        trajectories = gt_data
        self.trajectories = gt_data
        trajectories = list(trajectories.keys())[self.config.local_rank::self.config.GPU_NUMBERS]
        return trajectories
        
    def eval(self) -> None:
        r"""Main method of trainer evaluation. 

        Returns:
            None
        """
        self.device = (
            torch.device("cuda", self.config.TORCH_GPU_ID)
            if torch.cuda.is_available()
            else torch.device("cpu")
        )


        if "tensorboard" in self.config.VIDEO_OPTION:
            assert (
                len(self.config.TENSORBOARD_DIR) > 0
            ), "Must specify a tensorboard directory for video display"
            os.makedirs(self.config.TENSORBOARD_DIR, exist_ok=True)
        if "disk" in self.config.VIDEO_OPTION:
            assert (
                len(self.config.VIDEO_DIR) > 0
            ), "Must specify a directory for storing videos on disk"

        world_size = self.config.GPU_NUMBERS
        self.world_size = world_size
        self.local_rank = self.config.local_rank

        self.config.defrost()
        self.config.TASK_CONFIG.DATASET.ROLES = ["guide"]
        self.config.TASK_CONFIG.TASK.MEASUREMENTS = ['POSITION',
                                                     'STEPS_TAKEN',
                                                     ]
        if 'HIGHTOLOW' in self.config.TASK_CONFIG.TASK.POSSIBLE_ACTIONS:
            idx = self.config.TASK_CONFIG.TASK.POSSIBLE_ACTIONS.index('HIGHTOLOW')
            self.config.TASK_CONFIG.TASK.POSSIBLE_ACTIONS[idx] = 'HIGHTOLOWEVAL'
        self.config.TASK_CONFIG.DATASET.LANGUAGES = self.config.EVAL.LANGUAGES
        self.config.TASK_CONFIG.DATASET.SPLIT = self.config.EVAL.SPLIT
        self.config.TASK_CONFIG.TASK.NDTW.SPLIT = self.config.EVAL.SPLIT
        self.config.TASK_CONFIG.TASK.SDTW.SPLIT = self.config.EVAL.SPLIT
        self.config.use_pbar = not is_slurm_batch_job()
        if 'rxr' in self.config.BASE_TASK_CONFIG_PATH:
            self.config.EVAL.trajectories_file = \
                self.config.EVAL.trajectories_file[:-8] + '_w' + \
                str(self.world_size) + '_r' + str(self.local_rank) + '.json.gz'
        
        # if choosing image
        resize_config = self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES
        config = self.config.TASK_CONFIG
        camera_orientations = get_camera_orientations(12)

        # sensor_uuids = []
        for sensor_type in ["RGB", "DEPTH"]:
            resizer_size = dict(resize_config)[sensor_type.lower()]
            sensor = getattr(config.SIMULATOR, f"{sensor_type}_SENSOR")
            for action, orient in camera_orientations.items():
                camera_template = f"{sensor_type}_{action}"
                camera_config = deepcopy(sensor)
                camera_config.ORIENTATION = camera_orientations[action]
                camera_config.UUID = camera_template.lower()
                # sensor_uuids.append(camera_config.UUID)
                setattr(config.SIMULATOR, camera_template, camera_config)
                config.SIMULATOR.AGENT_0.SENSORS.append(camera_template)
                resize_config.append((camera_template.lower(), resizer_size))
        self.config.RL.POLICY.OBS_TRANSFORMS.RESIZER_PER_SENSOR.SIZES = resize_config
        self.config.TASK_CONFIG = config
        self.config.SENSORS = config.SIMULATOR.AGENT_0.SENSORS
        
        self.config.freeze()
        torch.cuda.set_device(self.device)
        if world_size > 1:
            distr.init_process_group(backend='nccl', init_method='env://')
            self.device = self.config.TORCH_GPU_IDS[self.local_rank]
            torch.cuda.set_device(self.device)
            self.config.defrost()
            self.config.TORCH_GPU_ID = self.config.TORCH_GPU_IDS[self.local_rank]
            self.config.freeze()
            
    
        self.traj = self.collect_val_traj()
        self._eval_envs = None
        try:
            self._eval_llm()
        finally:
            if self._eval_envs is not None:
                active_error = sys.exc_info()[0] is not None
                try:
                    self._eval_envs.close()
                except Exception:
                    workers = list(getattr(self._eval_envs, "_workers", ()))
                    workers += [item[-1] for item in getattr(self._eval_envs, "_paused", ())]
                    for worker in workers:
                        if worker.is_alive():
                            worker.terminate()
                        worker.join(timeout=5)
                        if worker.is_alive():
                            worker.kill()
                            worker.join(timeout=5)
                    self._eval_envs._is_closed = True
                    if active_error:
                        logger.exception("Failed to close VectorEnv cleanly")
                    else:
                        raise

