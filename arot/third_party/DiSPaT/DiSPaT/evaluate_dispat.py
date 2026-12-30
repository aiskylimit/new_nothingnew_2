import os
from pathlib import Path
import argparse
import numpy as np
import torch
import time
import sys
import torch.distributed as dist

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from SFT.anollm import AnoLLM
from evaluate.data_utils import load_data, DATA_MAP, get_text_columns, get_max_length_dict
from evaluate.compute_metrics import compute_detection_metrics


def get_args():
	parser = argparse.ArgumentParser()
	parser.add_argument("--dataset", type=str, default='wine',
					choices=[d.lower() for d in DATA_MAP.keys()],
					help="Name of datasets in the ODDS benchmark")
	parser.add_argument("--exp_dir", type=str, default=None,
					help="Experiment directory. Used to save scores and metrics.")
	parser.add_argument("--model_dir", type=str, required=True,
					help="Path to the trained model directory (must contain config.json).")
	parser.add_argument("--setting", type=str, default='semi_supervised',
					choices=['semi_supervised', 'unsupervised'])

	parser.add_argument("--data_dir", type=str, default='dataset')
	parser.add_argument("--n_splits", type=int, default=5)
	parser.add_argument("--split_idx", type=int, default=0)
	parser.add_argument("--binning", type=str,
					choices=['quantile', 'equal_width', 'language', 'none', 'standard'],
					default='standard')
	parser.add_argument("--n_buckets", type=int, default=10)
	parser.add_argument("--remove_feature_name", action='store_true')

	parser.add_argument("--model", type=str,
					choices=['gpt2', 'distilgpt2', 'smol', 'smol-360', 'smol-1.7b'],
					default='smol-360')
	parser.add_argument("--lora", action='store_true', default=False)
	parser.add_argument("--no_random_permutation", action='store_true', default=False)

	parser.add_argument("--batch_size", type=int, default=128)
	parser.add_argument("--n_permutations", type=int, default=21)

	args = parser.parse_args()

	if args.model == 'smol':
		args.model = 'HuggingFaceTB/SmolLM-135M'
	elif args.model == 'smol-360':
		args.model = 'HuggingFaceTB/SmolLM-360M'
	elif args.model == 'smol-1.7b':
		args.model = 'HuggingFaceTB/SmolLM-1.7B'

	return args


def main():
	local_rank = int(os.environ.get("LOCAL_RANK", 0))
	distributed = dist.is_available() and dist.is_initialized()
	world_size = dist.get_world_size() if distributed else 1
	use_cuda = torch.cuda.is_available()
	if use_cuda:
		torch.cuda.set_device(local_rank)

	args = get_args()

	if args.exp_dir is None:
		args.exp_dir = Path('exp_dispat') / args.dataset / args.setting / f"split{args.n_splits}" / f"split{args.split_idx}"
	else:
		args.exp_dir = Path(args.exp_dir)

	if not args.exp_dir.exists():
		raise ValueError(f"Experiment directory {args.exp_dir} does not exist")

	model_path = Path(args.model_dir)
	if not (model_path / 'config.json').exists():
		raise FileNotFoundError(f"Model not found at {model_path} (missing config.json).")

	run_name = model_path.name

	score_dir = args.exp_dir / 'scores'
	score_path = score_dir / f"{run_name}.npy"
	rank = dist.get_rank() if distributed else 0
	if rank == 0:
		os.makedirs(score_dir, exist_ok=True)
		print(f"score_path: {score_path}")

	if score_path.exists():
		if rank == 0:
			print(f"Scores already exist at {score_path}, skip inference.")
		if distributed:
			dist.destroy_process_group()
		return

	X_train, X_test, y_train, y_test = load_data(args)

	efficient_finetuning = 'lora' if args.lora else ''
	max_length_dict = get_max_length_dict(args.dataset)
	text_columns = get_text_columns(args.dataset)
	model = AnoLLM(
		args.model,
		efficient_finetuning=efficient_finetuning,
		max_length_dict=max_length_dict,
		textual_columns=text_columns,
		no_random_permutation=args.no_random_permutation,
	)
	print(text_columns, max_length_dict)

	print(f"Loading HuggingFace format model from {model_path}")
	model.load_from_state_dict(model_path)

	device = torch.device(f"cuda:{local_rank}") if use_cuda else torch.device("cpu")
	model.model.to(device)

	if distributed and world_size > 1:
		if use_cuda:
			model.model = torch.nn.parallel.DistributedDataParallel(
				model.model, device_ids=[local_rank], output_device=local_rank
			)
		else:
			model.model = torch.nn.parallel.DistributedDataParallel(model.model)

	remainder = args.n_permutations % world_size
	n_perm = args.n_permutations // world_size
	n_perm = n_perm + 1 if local_rank < remainder else n_perm

	start_time = time.time()
	scores = model.decision_function(
		X_test,
		n_permutations=n_perm,
		batch_size=args.batch_size,
		device="cuda" if use_cuda else "cpu",
	)
	end_time = time.time()

	if distributed and world_size > 1:
		all_scores = [None for _ in range(world_size)]
		dist.all_gather_object(all_scores, scores)
	else:
		all_scores = [scores]

	if rank == 0:
		print("Inference time:", end_time - start_time)

		run_time_dir = args.exp_dir / "run_time" / "test"
		os.makedirs(run_time_dir, exist_ok=True)
		with open(run_time_dir / f"{run_name}.txt", 'w') as f:
			f.write(str(end_time - start_time))

		combined_scores = np.concatenate(all_scores, axis=1) if len(all_scores) > 1 else all_scores[0]
		mean_scores = np.mean(combined_scores, axis=1)
		np.save(score_path, mean_scores)
		np.save(score_dir / f"raw_{run_name}.npy", combined_scores)
		print(f"Scores saved to {score_path}")

		y_test_flat = y_test.flatten() if len(y_test.shape) > 1 else y_test
		print(f"Mean score (normal): {np.mean(mean_scores[y_test_flat == 0]):.4f}")
		print(f"Mean score (anomaly): {np.mean(mean_scores[y_test_flat == 1]):.4f}")

		auc_roc, auc_pr, f1, precision, recall = compute_detection_metrics(y_test_flat, mean_scores)
		result_line = f"{run_name:30s}: AUC-ROC: {auc_roc:.4f} ( 1), AUC-PR: {auc_pr:.4f} ( 1), F1: {f1:.4f} ( 1), P: {precision:.4f} ( 1), R: {recall:.4f} ( 1)"
		print("-" * 100)
		print(result_line)

		exp_root = args.exp_dir.parents[1] if len(args.exp_dir.parents) >= 2 else args.exp_dir.parent
		evaluate_file = exp_root / 'evaluation_dispat.txt'
		with open(evaluate_file, 'a') as f:
			f.write(result_line + '\n')
		print(f"Metrics saved to {evaluate_file}")

	if distributed:
		dist.destroy_process_group()


if __name__ == '__main__':
	world_size_env = int(os.environ.get("WORLD_SIZE", "1"))
	if world_size_env > 1:
		backend = "nccl" if torch.cuda.is_available() else "gloo"
		dist.init_process_group(backend=backend)
	main()
