"""Keep the newest 3 checkpoints: full state on latest, weights-only on previous 2."""

import os
import re
import shutil
from pathlib import Path

from cosmos_framework.utils import distributed, log
from cosmos_framework.utils.callback import Callback

FULL_COMPONENTS = ("model", "optim", "scheduler", "trainer")
NON_WEIGHT_COMPONENTS = ("optim", "scheduler", "trainer")


def prune_older_checkpoints(directory, iteration, keep_last=None):
    """Keep the latest `keep_last` checkpoints:
    - newest (1st): keep full checkpoint (model + optim + scheduler + trainer)
    - 2nd .. keep_last: strip optim/scheduler/trainer, keep weights (model/) only
    - older than keep_last: remove entire iteration directory
    """
    if keep_last is None:
        keep_last = int(os.environ.get("COSMOS_KEEP_LAST_CKPTS", "3"))
    root = Path(directory).resolve()
    current_name = f"iter_{iteration:09d}"
    latest = root / "latest_checkpoint.txt"
    if not latest.is_file() or latest.read_text().strip() != current_name:
        log.warning(f"Checkpoint retention skipped: latest pointer does not identify {current_name}")
        return []
    current = root / current_name
    if current.is_symlink() or not all((current / name / ".metadata").is_file() for name in FULL_COMPONENTS):
        log.warning(f"Checkpoint retention skipped: {current_name} is not a complete training checkpoint")
        return []

    iters = []
    for candidate in root.iterdir():
        match = re.fullmatch(r"iter_([0-9]{9,})", candidate.name)
        if not match or candidate.is_symlink() or not candidate.is_dir():
            continue
        if candidate.resolve().parent != root:
            continue
        step = int(match[1])
        if step <= iteration:
            iters.append((step, candidate))

    iters.sort(key=lambda x: x[0], reverse=True)
    removed = []
    for rank, (step, candidate) in enumerate(iters):
        if rank == 0:
            # Newest checkpoint: keep full state (model + optim + scheduler + trainer)
            continue
        elif rank < keep_last:
            # 2nd..keep_last checkpoints: strip optim/scheduler/trainer, keep model weights only
            stripped = []
            for comp in NON_WEIGHT_COMPONENTS:
                comp_path = candidate / comp
                if comp_path.exists() and not comp_path.is_symlink():
                    shutil.rmtree(comp_path) if comp_path.is_dir() else comp_path.unlink()
                    stripped.append(comp)
            if stripped:
                log.info(f"Checkpoint retention: stripped {stripped} from {candidate.name} (weights-only)")
        else:
            shutil.rmtree(candidate)
            removed.append(candidate.name)
            log.info(f"Checkpoint retention: removed {candidate.name}; kept latest {keep_last} ending at {current_name}")
    return removed


class KeepLatestCheckpoint(Callback):
    """Registered separately from optional TensorBoard/performance monitoring."""

    def on_train_start(self, model, iteration=0):
        if self.trainer.checkpointer.save_to_object_store:
            raise ValueError("KeepLatestCheckpoint requires a local or mounted filesystem output directory")

    def on_save_checkpoint_success(self, iteration=0, elapsed_time=0):
        if distributed.is_rank0():
            prune_older_checkpoints(self.trainer.checkpointer.save_dirname, iteration)
