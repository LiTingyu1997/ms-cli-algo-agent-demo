机器：root@8.92.7.134
环境：conda activate qwen3
路径：/mnt/data1/lty
修改镜像：export HF_ENDPOINT=https://hf-mirror.com

实验1：4p fsdp
启动命令：accelerate launch --num_processes 4 train_qwen3_gpu.py

实验1：4p ddp
启动命令：torchrun --nproc_per_node=4 train_qwen3_gpu_ddp.py