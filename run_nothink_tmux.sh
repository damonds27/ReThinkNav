#!/usr/bin/env bash
set -euo pipefail

export DISPLAY=:0
export XAUTHORITY=/run/user/1000/gdm/Xauthority

SESSION="nothink"
PROJECT="$HOME/project/2026.12/ReThinkNav"
PYTHON="$HOME/anaconda3/envs/opennav/bin/python"
LOG="$PROJECT/logs/nothink_batch_tmux.log"
SCRIPT="$PROJECT/run_nothink_tmux.sh"

if [[ "${1:-}" == "--run" ]]; then
    cd "$PROJECT"

    echo "开始时间：$(date)"
    "$PYTHON" run.py \
        --exp_name VL-nothink-batch-100-retry \
        --exp-config run_ReThinkNav.yaml \
        --llm qwen3.8:27b \
        --api_key not-needed \
        --target_episode_ids 0 \
        SIMULATOR_GPU_IDS '[0]' \
        TORCH_GPU_ID 0 \
        TORCH_GPU_IDS '[0]' \
        EVAL.SPLIT val_unseen 2>&1 | tee -a "$LOG"

    echo "结束时间：$(date)" | tee -a "$LOG"
    exit
fi

if ps -p 169236 -o args= | grep -q '[r]un.py'; then
    echo "Think 进程 169236 仍在运行，请先检查，不启动 NoThink。"
    exit 1
fi

if tmux has-session -t "=$SESSION" 2>/dev/null; then
    echo "tmux 会话 $SESSION 已存在，查看命令："
    echo "tmux attach -t $SESSION"
    exit 1
fi

if [[ -e "$PROJECT/logs/eval_results/VL-nothink-batch-100-retry" ]]; then
    echo "结果目录已存在，为避免混入旧结果，脚本未启动。"
    echo "请检查结果，或修改脚本中的实验名。"
    exit 1
fi

mkdir -p "$PROJECT/logs"
tmux new-session -d -s "$SESSION" "bash '$SCRIPT' --run"

echo "已启动 tmux 会话：$SESSION"
echo "查看运行画面：tmux attach -t $SESSION"
echo "查看日志：tail -f $LOG"
