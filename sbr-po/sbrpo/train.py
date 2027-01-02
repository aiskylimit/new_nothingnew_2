"""Training entry point: the steps of open_r1/intuitor.py, with local files only.

    accelerate launch ... --module sbrpo.train --config configs/math_1.5b.yaml --model_name_or_path ... --train_file ...
"""

import hashlib
import json
import logging
import os
import sys
from dataclasses import dataclass

import datasets
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
from transformers.trainer_utils import get_last_checkpoint
from trl import ModelConfig, TrlParser

from sbrpo.rewards import accuracy_reward
from sbrpo.trainer import SBRPOConfig, SBRPOTrainer

MATH_TRAIN = (7500, "af4b5f1d6b38466a8b3ba1fbf7fd75b2a3983d77fdab7f0c79d73f4c582a205e")  # the data of the paper


@dataclass
class ScriptArguments:
    train_file: str
    system_prompt: str


def load_math(path, expected=MATH_TRAIN):
    data = datasets.load_dataset("parquet", data_files={"train": path}, split="train")
    digest = hashlib.sha256()
    for row in data:
        digest.update(json.dumps(row, sort_keys=True, default=str).encode())
    if (len(data), digest.hexdigest()) != expected:
        raise ValueError(f"{path} is not the training set of the paper: {len(data)} rows, {digest.hexdigest()}")
    return data


def main(script_args, training_args, model_args):
    set_seed(training_args.seed)
    logging.basicConfig(format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S", stream=sys.stdout)
    transformers.utils.logging.set_verbosity(training_args.get_process_log_level())

    def make_conversation(example, row):
        return {
            "row": row,  # for rollouts.jsonl
            "prompt": [
                {"role": "system", "content": script_args.system_prompt},
                {"role": "user", "content": example["problem"]},
            ]
        }

    data = load_math(script_args.train_file).map(make_conversation, with_indices=True)
    tokenizer = AutoTokenizer.from_pretrained(model_args.model_name_or_path)
    model = AutoModelForCausalLM.from_pretrained(
        model_args.model_name_or_path,
        attn_implementation=model_args.attn_implementation,
        torch_dtype=getattr(torch, model_args.torch_dtype),
        use_cache=not training_args.gradient_checkpointing,
    )
    trainer = SBRPOTrainer(
        model=model, reward_funcs=[accuracy_reward], args=training_args, train_dataset=data, processing_class=tokenizer
    )
    last = get_last_checkpoint(training_args.output_dir) if os.path.isdir(training_args.output_dir) else None
    print(f"Training {training_args.output_dir}" + (f", resuming from {last}" if last else ""), flush=True)
    trainer.train(resume_from_checkpoint=last)
    trainer.save_state()
    trainer.model.config.use_cache = True
    trainer.save_model(training_args.output_dir)


if __name__ == "__main__":
    main(*TrlParser((ScriptArguments, SBRPOConfig, ModelConfig)).parse_args_and_config())
