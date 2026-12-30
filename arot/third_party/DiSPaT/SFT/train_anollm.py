import os
from pathlib import Path
import numpy as np
import argparse
import torch.distributed as dist
import torch
import wandb
import time
import sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from SFT.anollm import AnoLLM
from evaluate.data_utils import load_data, DATA_MAP, get_text_columns, get_max_length_dict

def get_args():
	parser = argparse.ArgumentParser()
	parser.add_argument("--dataset", type = str, default='wine', choices = [d.lower() for d in DATA_MAP.keys()],
					help="Name of datasets in the ODDS benchmark")
	parser.add_argument("--exp_dir", type = str, default=None)

	parser.add_argument("--setting", type = str, default='semi_supervised', choices = ['semi_supervised', 'unsupervised'], help="semi_supervised:an uncontaminated, unsupervised setting; unsupervised:a contaminated, unsupervised setting")

	parser.add_argument("--wandb", action='store_true')
	parser.add_argument("--entity", type = str, default = None)
	parser.add_argument("--project", type = str, default = 'SFT')

	parser.add_argument("--data_dir", type = str, default='dataset')

	parser.add_argument("--n_splits", type = int, default=5)
	parser.add_argument("--split_idx", type = int, default=0)

	parser.add_argument("--train_ratio", type = float, default=0.5)
	parser.add_argument("--seed", type = int, default=42)

	parser.add_argument("--binning", type = str, choices=['quantile', 'equal_width', 'language', 'none', 'standard'], default='standard')
	parser.add_argument("--n_buckets", type = int, default=10)
	parser.add_argument("--remove_feature_name", action = 'store_true')

	parser.add_argument("--model", type = str, choices = ['gpt2', 'distilgpt2', 'smol', 'smol-360', 'smol-1.7b'], default='smol')
	parser.add_argument("--batch_size", type = int, default=32)
	parser.add_argument("--lr", type = float, default=5e-5)
	parser.add_argument("--lora", action='store_true', default=False)
	parser.add_argument("--max_steps", type = int, default=2000)
	parser.add_argument("--eval_steps", type = int, default = 1000)
	parser.add_argument("--no_random_permutation", action='store_true', default=False)

	args = parser.parse_args()
	if args.exp_dir is None:
		args.exp_dir = Path('exp') / args.dataset / args.setting / "split{}".format(args.n_splits) / "split{}".format(args.split_idx)
	else:
		args.exp_dir = Path(args.exp_dir)

	if args.model == 'smol':
		args.model = 'HuggingFaceTB/SmolLM-135M'
	elif args.model == 'smol-360':
		args.model = 'HuggingFaceTB/SmolLM-360M'
	elif args.model == 'smol-1.7b':
		args.model = 'HuggingFaceTB/SmolLM-1.7B'

	args.save_dir = args.exp_dir / 'models'
	os.makedirs(args.save_dir, exist_ok = True)

	return args

def get_run_name(args):
	name = 'anollm' 
	name += '_lr{:.0e}'.format(args.lr)
	name += '_{}'.format(args.binning)
	
	if args.model == 'HuggingFaceTB/SmolLM-135M': 
		name += '_smolLM'
	elif args.model == 'HuggingFaceTB/SmolLM-360M':
		name += '_smolLM360'
	elif args.model == 'HuggingFaceTB/SmolLM-1.7B':
		name += '_smolLM1.7B'
	else:
		name += '_' + args.model
	
	if args.no_random_permutation:
		name += '_no_random_permutation'	
	
	if args.lora:
		name += '_lora'
	name += "_test"
	return name


def main():
	local_rank = int(os.environ.get("LOCAL_RANK", 0))
	use_cuda = torch.cuda.is_available()
	if use_cuda:
		torch.cuda.set_device(local_rank)

	args = get_args()

	distributed = dist.is_available() and dist.is_initialized()
	rank = dist.get_rank() if distributed else 0
	if rank == 0:
		X_train, X_test, y_train, y_test = load_data(args)
	if distributed:
		dist.barrier()
	if (distributed and rank != 0) or (not distributed and rank != 0):
		X_train, X_test, y_train, y_test = load_data(args)
	if distributed:
		dist.barrier()
	
	run_name = get_run_name(args)
	efficient_finetuning = 'lora' if args.lora else ''
	hf_model_dir = args.save_dir / run_name
	dataset_tmp_path = args.save_dir / (run_name + '_data')

	os.makedirs(dataset_tmp_path, exist_ok=True)
	if (hf_model_dir / 'config.json').exists():
		print(f"Model already exists at {hf_model_dir}, skipping training.")
		return

	max_length_dict = get_max_length_dict(args.dataset)
	text_columns = get_text_columns(args.dataset)
	def get_model():
		model = AnoLLM(args.model,
					batch_size=args.batch_size,
					max_steps = args.max_steps,
					efficient_finetuning = efficient_finetuning,
					max_length_dict=max_length_dict, 
					textual_columns = text_columns,
					no_random_permutation=args.no_random_permutation,
					bf16=True,
					adam_beta2=0.99,
					adam_epsilon=1e-7,
					learning_rate=args.lr,
				)
		return model

	if rank == 0:
		anollm = get_model()
	if distributed:
		dist.barrier()
	if rank != 0:
		anollm = get_model()
	if distributed:
		dist.barrier()

	device = torch.device(f"cuda:{local_rank}") if use_cuda else torch.device("cpu")
	anollm.model.to(device)

	if dist.is_initialized() and dist.get_world_size() > 1:
		if use_cuda:
			anollm.model = torch.nn.parallel.DistributedDataParallel(
				anollm.model, device_ids=[local_rank], output_device=local_rank
			)
		else:
			anollm.model = torch.nn.parallel.DistributedDataParallel(anollm.model)
	if args.wandb and rank == 0:
		run = wandb.init(
			entity=args.entity,
			project=args.project,
			name = "{}_splits{}_{}_{}".format(args.dataset, args.split_idx, args.n_splits, run_name),
		)
	if not args.wandb:
		X_test, y_test = None, None

	start_time = time.time()
	trainer = anollm.fit(X_train, X_train.columns.to_list(),
					  use_wandb = args.wandb,
					  data_val=X_test,
					  label_val = y_test,
					  eval_steps = args.eval_steps,
					  processed_data_dir = dataset_tmp_path,
			)
	end_time = time.time()

	if rank == 0:
		print("Training time:", end_time - start_time)
		run_time_dir = args.exp_dir / "run_time" / "train"
		os.makedirs(run_time_dir, exist_ok = True)
		run_time_path = run_time_dir / "{}.txt".format(run_name)
		with open(run_time_path, 'w') as f:
			f.write(str(end_time - start_time))

		hf_model_dir = args.save_dir / run_name
		print(f"Saving model to {hf_model_dir}")
		anollm.save_pretrained(str(hf_model_dir))

	if distributed:
		dist.destroy_process_group()

if __name__ == "__main__":
	world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
	if world_size_env > 1:
		backend = "nccl" if torch.cuda.is_available() else "gloo"
		dist.init_process_group(backend=backend)
	main()