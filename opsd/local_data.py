from pathlib import Path
from random import Random

from datasets import Dataset, DatasetDict, load_from_disk


def load_local_split(dataset_path: str, split: str = "train") -> Dataset:
    path = Path(dataset_path).expanduser().resolve()
    if not path.exists():
        raise FileNotFoundError(f"Local dataset does not exist: {path}")

    dataset = load_from_disk(str(path))
    if isinstance(dataset, DatasetDict):
        if split not in dataset:
            raise KeyError(f"Split {split!r} is not available in {path}: {list(dataset)}")
        dataset = dataset[split]
    if not isinstance(dataset, Dataset):
        raise TypeError(f"Expected a Dataset at {path}, got {type(dataset).__name__}")
    return dataset


def with_random_teacher_solutions(dataset: Dataset, seed: int) -> Dataset:
    """Assign each distinct problem one fixed solution from a different problem."""
    problems = [" ".join(problem.split()) for problem in dataset["problem"]]
    solutions = dataset["solution"]
    groups: dict[str, list[int]] = {}
    for index, problem in enumerate(problems):
        groups.setdefault(problem, []).append(index)
    if len(groups) < 2:
        raise ValueError("Random teacher solutions require at least two distinct training problems.")

    # Place each problem's rows in one contiguous block so sampling can skip
    # the entire source block while remaining uniform over the other rows.
    ordered_indices = [index for group in groups.values() for index in group]
    rng = Random(seed)
    assigned = {}
    start = 0
    for problem, group in groups.items():
        donor = rng.randrange(len(problems) - len(group))
        if donor >= start:
            donor += len(group)
        assigned[problem] = solutions[ordered_indices[donor]]
        start += len(group)

    return dataset.add_column("teacher_solution", [assigned[problem] for problem in problems])
