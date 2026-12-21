# ReThinkNav: Zero-Shot Vision-and-Language Navigation with Open-Source LLMs via Contextual Reasoning and Loop Recovery

### Installation

```bash
conda create -n rethinknav python=3.8
conda activate rethinknav
```

#### Install Habitat and Dependencies
This project builds upon [Discrete-Continuous-VLN](https://github.com/YanyuanQiao/Open-Nav). Please follow the steps below:

1. You could follow the [Discrete-Continuous-VLN](https://github.com/YicongHong/Discrete-Continuous-VLN) to install [`habitat-lab`](https://github.com/facebookresearch/habitat-lab) and [`habitat-sim`](https://github.com/facebookresearch/habitat-sim) by following the official Habitat installation guide.
2. We use Habitat [`v0.1.7`](https://github.com/facebookresearch/habitat-lab/releases/tag/v0.1.7) in our experiments, the same version used in [VLN-CE](https://github.com/jacobkrantz/VLN-CE) to ensure compatibility.
3. You may refer to **requirements.txt** or **environment.yml** in this repository for the exact package versions used.

Note: Our installation instructions are adapted from Open-Nav.

### Dataset
[Download Here](https://drive.google.com/file/d/1SfrPWqCIiivwduCYPMe-Za1wOt4eU6G9/view?usp=sharing)


Please place the downloaded files under: 

> data/datasets/R2R_VLNCE_v1-2_preprocessed/val_unseen/


### Scenes: Matterport3D

We use **Matterport3D (MP3D)** scene reconstructions in this project.

You can obtain the dataset by following the instructions on the [official Matterport3D project page](https://niessner.github.io/Matterport/). The download script `download_mp.py` is required to fetch the scenes.

To download the scenes:

> Requires **Python 2.7**.

```bash
python download_mp.py --task habitat -o data/scene_datasets/mp3d/
```

Expected directory structure:
```
- data/
  - scene_datasets/
    - mp3d/
      - {scene_id}/
        - {scene_id}.glb
        - {scene_id}_semantic.ply
        - {scene_id}.house
        - {scene_id}.navmesh
```

### Trained Network Weights

We provide several pre-trained models to support waypoint prediction and visual encoding in the ReThinkNav framework.

#### Candidate Waypoint Predictor

Path: 
> waypoint_prediction/checkpoints/check_val_best_avg_wayscore

- [RGB-D (FoV 90) weights used in our paper](https://drive.google.com/file/d/16Vk3ummmyLvpQr16TzBL-iwZNlrELOdk/view?usp=sharing)
- [Depth-only (FoV 90, R2R-CE)](https://drive.google.com/file/d/1goXbgLP2om9LsEQZ5XvB0UpGK4A5SGJC/view?usp=sharing)

These models are used to predict candidate waypoints in the environment from visual input.


#### Visual Encoder (ResNet-50 for Depth)

Path:
> data/pretrained_models/ddppo-models/gibson-2plus-resnet50.pth

- Download link: [ResNet-50 pretrained on Gibson for DD-PPO](https://zenodo.org/record/6634113/files/gibson-2plus-resnet50.pth)

This ResNet-50 depth encoder is trained for PointGoal navigation on the Gibson dataset and used to extract visual features from depth images.

#### External VLM Models

Some external models are required for Scene Perception:

- [**SpatialBot**](https://github.com/BAAI-DCAI/SpatialBot)
- [**RAM (Recognize Anything Model)**](https://github.com/xinyu1205/recognize-anything)

Please refer to their respective repositories for model download and setup instructions. These models are used to get spatial visual information to support the reasoning process of open-source LLMs.

Clone or place them under the root directory:

Path: 
> recognize_anything/

> SpatialBot3B/


## Inference

To run inference with ReThinkNav, use the provided ollama.py:

```bash
python ollama.py
```

### Choosing the Language Model
Before running inference with ReThinkNav, make sure to deploy your LLM. We use QWEN3-32B as the main navigator.
You can specify which LLM to use via the --llm argument in the ollama.py
Open-source LLMs must be deployed separately and configured before use.

### Resumable batch evaluation
For resumable batches, use `batch_eval.py`. For example, to evaluate
Episodes 11 and 312 in Joint Think mode:

```bash
python -B batch_eval.py --exp-name joint-think-11-312 --navigation-mode joint --thinking \
  --episode-ids 11,312 --confirm-exclusive-ollama
```

The selection applies to this invocation and does not change the full 100
Episode evaluation target. Episodes run in the dataset's scene order. Completed
results are skipped, and timeouts are deferred for the current invocation.
Without `--episode-ids`, Episode 810 is deferred by default. With an explicit
selection, include `--skip-episode-ids 810` to defer it, or use
`--skip-episode-ids ''` to defer none.


### Modifying Evaluation Episodes
To change the number of evaluation episodes, edit the following field in:
```
habitat_extensions/config/vlnce_task.yaml
```
Locate this section and modify EPISODES_TO_LOAD:

```yaml
DATASET:
  TYPE: VLN-CE-v1
  SPLIT: val_unseen
  DATA_PATH: data/datasets/R2R_VLNCE_v1-2_preprocessed/{split}/OpenNav_R2R-CE_100_bertidx.json.gz
  SCENES_DIR: data/scene_datasets/
  EPISODES_TO_LOAD: 1  # Change this to run more episodes
```


## Offline trajectory visualization

From the repository root in the Habitat 0.1.7 evaluation environment (with matplotlib installed):

```bash
python -m vlnce_baselines.common.analysis.visualization.trajectory --exp-name VL-think-batch-100 --episode-id 7
python -m vlnce_baselines.common.analysis.visualization.trajectory --exp-name VL-think-batch-100 VL-nothink-batch-100-retry --episode-id 7
```

Use `--all` instead of `--episode-id` to draw all common completed episodes,
or `--annotate-steps` to number historical decision poses. Default output:
`logs/visualizations/<experiment or comparison>/<episode>/`, containing 300-DPI PNG,
PDF (vector paths/text over a raster occupancy map), and source/run metadata.
The tool loads the scene's existing .navmesh with Habitat PathFinder; no new
navigation inference, Ollama or model API is required. Run it on the evaluation
machine (same timezone for matching run timestamps). Override `--scenes-dir`,
`--dataset` or `--gt` if the local layout differs.

Historical runs use the completed JSONL record, matching run manifest and
`cache/*/<episode_id>_position.json`. Those are decision-time poses and do not
guarantee the full executed path or terminal pose; plots label them accordingly
and reject missing/ambiguous data instead of borrowing an older run. GT is the
dataset's `locations` used for nDTW, not the geometric shortest path. The map
is a start-floor slice; cross-level projections are explicitly flagged.

For future direct evaluations, pass `--save-trajectories` before config overrides
to save the metric paths and independently observed final pose in
`logs/experiment_artifacts/<experiment>/<run>/trajectories/<episode_id>.json`.
This flag is optional; it changes no navigation decisions or metric computations.
The renderer reuses the Habitat top-down mapping pattern also used by
[SmartWay-Code](https://github.com/sxyxs/SmartWay-Code), but exports static
comparison figures rather than navigation videos.

## 🙏 Acknowledgements

We acknowledge that some parts of our code are adapted from existing open-source projects. Specifically, we reference the following repositories: **[Open-Nav](https://github.com/YanyuanQiao/Open-Nav)**, **[DiscussNav](https://github.com/LYX0501/DiscussNav)**, **[Discrete-Continuous-VLN](https://github.com/YicongHong/Discrete-Continuous-VLN)**, **[SpatialBot](https://github.com/BAAI-DCAI/SpatialBot)**, **[RAM](https://github.com/xinyu1205/recognize-anything)**



按实验和原始运行目录生成 Episode 统计（重复运行前请先移动已有统计文件）：

```bash
~/anaconda3/envs/opennav/bin/python vlnce_baselines/common/analysis/episode_stats.py \
  --exp-name VL-think-batch-100 \
  --run-dir logs/experiment_artifacts/VL-think-batch-100/20261218_162117_459222
```

统计文件保存在 `logs/analysis/<exp_name>/<run_timestamp>/`。空值表示未知，LLM 请求次数只统计有成功响应的请求，耗尽重试的请求不会计入；Token 是已有 usage 的合计，可能存在缺失。
