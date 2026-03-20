# MindSpore NPU training Demo

## 实验一：Qwen3 0.6B （transformers） 四卡训练 DDP

### 简介

本目录记录基于 MindSpore + Ascend NPU 的实验一，用于验证 `Qwen/Qwen3-0.6B` 在 4 卡 DDP 场景下的训练情况，并与 `torch-npu` 版本对照 loss 下降趋势。

- 代码仓路径：`https://github.com/The-truthh/mindone/tree/transformers-training-demo`
- 运行脚本：`test_ddp_qwen3.py`

### 运行方式

```bash
conda activate zjy_ms_270
source /home/cann_custom_path/8.2.RC1/ascend-toolkit/set_env.sh
cd /home/zhangjunyuan/DevPy/transformers-training-demo/mindone/
msrun --worker_num=4 --local_worker_num=4 --master_port=8118 --log_dir=msrun_log --join=True python test_ddp_qwen3.py
```
