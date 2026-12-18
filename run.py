#!/usr/bin/env python3
import os
from datetime import datetime
import yaml
import torch
import random
import argparse
import numpy as np
from habitat import logger
import habitat_extensions  # noqa: F401
import vlnce_baselines     # noqa: F401
from vlnce_baselines.config.default import get_config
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
    args = parser.parse_args()
    run_exp(**vars(args))




def modify_config(config_path, output_path, new_target_episode_id):
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)

    if 'DATASET' in config and 'TARGET_EPISODE_IDS' in config['DATASET']:
        config['DATASET']['TARGET_EPISODE_IDS'] = new_target_episode_id
        print(f"TARGET_EPISODE_IDS is {new_target_episode_id}")
    else:
        print("Can Not Find DATASET.TARGET_EPISODE_IDS")

    with open(output_path, 'w') as f:
        yaml.dump(config, f, sort_keys=False)
    
def run_exp(exp_name: str, exp_config: str, 
            opts=None, local_rank=None,
            llm: str = None, api_key: str = None, target_episode_ids: int = 181,
            resume_episode_ids: str = "", timeout_fallback: bool = False,
            timeout_fallback_seed: int = 0) -> None:
    config_path = "habitat_extensions/config/vlnce_task.yaml"        
    output_path = "habitat_extensions/config/vlnce_task.yaml"
    new_target_episode_id = target_episode_ids      
    modify_config(config_path, output_path, new_target_episode_id)
    
    config = get_config(exp_config, opts)
    config.defrost()

    config.CHECKPOINT_FOLDER += exp_name
    if os.path.isdir(config.EVAL_CKPT_PATH_DIR):
        config.EVAL_CKPT_PATH_DIR += exp_name
    config.RESULTS_DIR += exp_name
    config.RUN_TIMESTAMP = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    config.LOG_FILE = f"{exp_name}_{config.RUN_TIMESTAMP}_{config.LOG_FILE}"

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
