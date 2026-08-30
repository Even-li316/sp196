#!/bin/bash
# EXP-012 启动器（幂等：完整版结果已存在则跳过，防队列重跑浪费 GPU）
# 完整版 json 含 "smoke": false；冒烟版是 "smoke": true
RESULT=/home/linux/tianshu/results/EXP012_xici_init.json
if [ -f "$RESULT" ] && grep -q '"smoke": false' "$RESULT"; then
  echo "EXP012 full result already exists, skip"
  exit 0
fi
cd /home/linux/tianshu/scripts
python3 train_xici_init_4morph.py
