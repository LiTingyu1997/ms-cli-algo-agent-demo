# Torch NPU training Demo

## 实验一：Qwen3 0.6B （transformers） 四卡训练 DDP

### 简介

本目录记录基于 PyTorch + `torch-npu` 的实验一，用于验证 `Qwen/Qwen3-0.6B` 在 4 卡 NPU 场景下的训练情况，并与 MindSpore 版本对照 loss 下降趋势。

- 代码仓路径：`https://github.com/huggingface/transformers/tree/v4.57-release`
- 运行脚本：`test_ddp_qwen3.py`

### 运行方式

```bash
conda activate zjy_torch_npu
source /home/cann_custom_path/8.5.0/ascend-toolkit/set_env.sh
cd /home/zhangjunyuan/DevPy/transformers/
torchrun --nproc_per_node 4 test_ddp_qwen3.py
```
