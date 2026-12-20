#!/usr/bin/env python3
import os
import sys
import json
from datetime import datetime
import torch
import random
import argparse
import numpy as np
from habitat import logger
import habitat_extensions  # noqa: F401
import vlnce_baselines     # noqa: F401
from vlnce_baselines.config.default import get_config
from vlnce_baselines.common.episode_resume import redact_startup_arguments, git_run_snapshot
from habitat_baselines.common.baseline_registry import baseline_registry
from habitat_extensions.measures import TopDownMapVLNCE

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--exp_name",
        type=str,
        default="test",
        required=True,
        help="experiment id that matches to exp-id in Notion log",
    )
    parser.add_argument(
        "--exp-config",
        type=str,
        required=True,
        help="path to config yaml containing info about experiment",
    )
    parser.add_argument(
        "opts",
        default=None,
        nargs=argparse.REMAINDER,
        help="Modify config options from command line",
    )
    parser.add_argument('--local_rank', type=int, default=0, help="local gpu id")
    parser.add_argument(
        "--llm",
        type=str,
        required=True,
        help="The LLM model to be used (e.g., gpt-4o-2024-08-06, Qwen/Qwen2.5-1.5B)",
    )
    parser.add_argument(
        "--api_key",
        type=str,
        required=True,
        help="API key for accessing the LLM service",
    )
    parser.add_argument(
        "--target_episode_ids", 
        type=int,
        default=0,
        help="target episode ids to load",
    )
    parser.add_argument(
        "--resume-episode-ids", default="",
        help="Comma-separated episode IDs to evaluate in this run; full evaluation targets remain unchanged",
    )
    parser.add_argument("--timeout-fallback", action="store_true",
                        help="Use a random valid waypoint after navigation inference timeout")
    parser.add_argument("--timeout-fallback-seed", type=int, default=0,
                        help="Independent seed for timeout fallback")
    parser.add_argument("--navigation-mode", choices=("baseline", "joint"), default="baseline")
    parser.add_argument("--thinking", action="store_true", help="Enable model reasoning")
    parser.add_argument("--navigation-video-fps", type=int, choices=range(1, 61), metavar="1..60", default=0, help="Encode episode video on completion (default: disabled)")
    parser.add_argument("--save-trajectories", action="store_true",
                        help="Export metric trajectories and final pose for offline plots")
    args = parser.parse_args()
    run_exp(**vars(args))




def run_exp(exp_name: str, exp_config: str, 
            opts=None, local_rank=None,
            llm: str = None, api_key: str = None, target_episode_ids: int = 181,
            resume_episode_ids: str = "", timeout_fallback: bool = False,
            timeout_fallback_seed: int = 0, thinking: bool = False,
            save_trajectories: bool = False, navigation_video_fps: int = 0,
            navigation_mode: str = "baseline") -> None:
    git_snapshot = git_run_snapshot()
    config = get_config(exp_config, opts)
    config.defrost()

    config.CHECKPOINT_FOLDER += exp_name
    if os.path.isdir(config.EVAL_CKPT_PATH_DIR):
        config.EVAL_CKPT_PATH_DIR += exp_name
    if not exp_name or exp_name in (".", "..") or os.path.basename(exp_name) != exp_name:
        raise ValueError("Experiment name must be a single directory name")
    config.RESULTS_DIR += exp_name
    config.RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    config.LOG_FILE = f"{exp_name}_{config.RUN_TIMESTAMP}_{config.LOG_FILE}"

    config.TASK_CONFIG.DATASET.TARGET_EPISODE_IDS = target_episode_ids
    config.EXPERIMENT_NAME = exp_name
    config.STARTUP_ARGUMENTS_JSON = json.dumps(redact_startup_arguments(sys.argv), ensure_ascii=False)
    config.GIT_SNAPSHOT_JSON = json.dumps(git_snapshot, ensure_ascii=False)
    config.EXPERIMENT_CONFIG_PATH = exp_config
    config.ARTIFACT_DIR = os.path.join("logs", "experiment_artifacts", exp_name, config.RUN_TIMESTAMP)
    config.VIDEO_DIR = os.path.join(config.ARTIFACT_DIR, "videos")
    config.TENSORBOARD_DIR = os.path.join(config.ARTIFACT_DIR, "tensorboard")
    config.NAVIGATION_MODE = navigation_mode
    config.THINKING = thinking
    config.NAVIGATION_VIDEO_FPS = navigation_video_fps
    config.SAVE_TRAJECTORIES = save_trajectories
    config.TASK_CONFIG.SEED = 0

    config.local_rank = local_rank

    config.TARGET_EPISODE_IDS = target_episode_ids
    config.RESUME_EPISODE_IDS = resume_episode_ids
    config.TIMEOUT_FALLBACK = timeout_fallback
    config.TIMEOUT_FALLBACK_SEED = timeout_fallback_seed




    if llm is not None:
        config.LLM = llm
    if api_key is not None:
        config.API_KEY = api_key

    config.freeze()
    
    log_dir = 'logs/running_log'
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    logger.add_filehandler(os.path.join(log_dir, config.LOG_FILE))

    random.seed(config.TASK_CONFIG.SEED)
    np.random.seed(config.TASK_CONFIG.SEED)
    torch.manual_seed(config.TASK_CONFIG.SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = False
    if torch.cuda.is_available():
        torch.set_num_threads(1)

    trainer_init = baseline_registry.get_trainer(config.TRAINER_NAME)
    assert trainer_init is not None, f"{config.TRAINER_NAME} is not supported"
    trainer = trainer_init(config)
    trainer.eval()
    
if __name__ == "__main__":
    __spec__ = None 
    main()
