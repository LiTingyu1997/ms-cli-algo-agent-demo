from dataclasses import dataclass, field
from typing import Optional

import evaluate
import mindspore as ms
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer, HfArgumentParser

from mindone.transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments
from mindone.transformers.mindspore_adapter import init_environment


class DDPTrainer(Trainer):
    def _get_train_sampler(self):
        return None


@dataclass
class MyArguments(TrainingArguments):
    model_name: str = field(default="Qwen/Qwen3-0.6B")
    dataset_name: str = field(default="yelp_review_full")
    output_dir: str = field(default="yelp_review_classifier")
    max_length: int = field(default=512)
    max_train_samples: int = field(default=1000)
    max_eval_samples: int = field(default=1000)
    per_device_train_batch_size: int = field(default=1)
    eval_strategy: str = field(default="epoch")
    logging_steps: int = field(default=10)
    bf16: bool = field(default=True)
    is_distribute: bool = field(default=True)
    do_eval: bool = field(default=True)
    jit_mode: bool = field(default=False)
    dataloader_num_workers: int = field(default=1)
    dataloader_drop_last: bool = field(default=False)
    save_strategy: str = field(default="no")


def main():
    parser = HfArgumentParser(MyArguments)
    args = parser.parse_args_into_dataclasses()[0]

    args.mode = ms.PYNATIVE_MODE
    args.device_target = "Ascend"
    args.jit_level = "O0"
    args.precision_mode = "must_keep_origin_dtype"
    args.max_device_memory = None
    init_environment(args)

    dataset = load_dataset(args.dataset_name)
    dataset["train"] = dataset["train"].shuffle(seed=42).select(range(args.max_train_samples))
    dataset["test"] = dataset["test"].shuffle(seed=42).select(range(args.max_eval_samples))

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)

    def tokenize(examples):
        return tokenizer(
            examples["text"],
            padding="max_length",
            truncation=True,
            max_length=args.max_length,
        )

    tokenized_datasets = dataset.map(tokenize, batched=True)
    train_dataset = tokenized_datasets["train"]
    eval_dataset = tokenized_datasets["test"]

    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        mindspore_dtype=ms.bfloat16 if args.bf16 else (ms.float16 if args.fp16 else None),
        num_labels=5,
    )

    compute_metrics: Optional[callable]
    if args.do_eval:
        metric = evaluate.load("accuracy")

        def compute_metrics(eval_pred):
            logits, labels = eval_pred
            predictions = np.argmax(logits, axis=-1)
            return metric.compute(predictions=predictions, references=labels)

    else:
        compute_metrics = None
        eval_dataset = None

    trainer = DDPTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        compute_metrics=compute_metrics,
    )

    trainer.train()


if __name__ == "__main__":
    main()
