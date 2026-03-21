import os
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)

# ---------- 初始化 DDP 环境 ----------
local_rank = int(os.environ["LOCAL_RANK"])   # 由启动器传入
torch.cuda.set_device(local_rank)
dist.init_process_group(backend="nccl")
device = torch.device("cuda", local_rank)

# ---------- 加载 tokenizer 和数据集 ----------
model_name = "Qwen/Qwen3-0.6B"
tokenizer = AutoTokenizer.from_pretrained(model_name)

dataset = load_dataset("karthiksagarn/astro_horoscope", split="train")

def tokenize(batch):
    return tokenizer(
        batch["horoscope"],
        truncation=True,
        max_length=512,
    )

dataset = dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)
dataset = dataset.train_test_split(test_size=0.1)

# ---------- 模型加载与 DDP 包装 ----------
model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
model = model.to(device)

# 在 DDP 包装之前启用梯度检查点
model.gradient_checkpointing_enable()

model = DDP(model, device_ids=[local_rank], output_device=local_rank)

# ---------- 配置 TrainingArguments ----------
# 注意：Trainer 内部其实已经支持分布式，但如果我们手动使用 DDP，
#       也可以继续用 Trainer，它会自动检测到 DDP 环境。
#       但如果想完全自己控制训练循环，也可以不用 Trainer。
#       这里为了最小改动，仍然使用 Trainer，但需要传入正确的 model 和数据处理。

training_args = TrainingArguments(
    output_dir="qwen3-finetuned",
    num_train_epochs=3,
    per_device_train_batch_size=2,
    gradient_accumulation_steps=8,
    gradient_checkpointing=False,          # 改为 False
    bf16=True,
    learning_rate=2e-5,
    logging_steps=1,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    local_rank=local_rank,
    remove_unused_columns=False,
)

# 注意：Trainer 会自动处理模型包装后的 DDP 对象，但需要确保 tokenizer 和 data_collator 正确
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset["train"],
    eval_dataset=dataset["test"],
    processing_class=tokenizer,
    data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
)

trainer.train()

# 清理进程组
dist.destroy_process_group()