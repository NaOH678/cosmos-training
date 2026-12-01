# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: OpenMDW-1.1

import gc

from cosmos_framework.callbacks.every_n import EveryN
from cosmos_framework.utils import log


class ManualGarbageCollection(EveryN):
    """
    Disable auto gc and manually trigger garbage collection every N iterations
    It is super useful for large scale training to reduce gpu sync time!
    Can reach 50% speedup.

    It is important to note that this callback only disables gc in main process and have auto gc enabled in subprocesses.

    We start disable gc after warm_up iterations to avoid disabling gc in subprocesses, such as dataloader, which can cause OOM
    """

    def __init__(self, *args, warm_up: int = 5, gc_level: int = 1, **kwargs):
        kwargs["barrier_after_run"] = False
        super().__init__(*args, **kwargs)

        self.counter = 0
        self.warm = warm_up
        self.gc_level = gc_level
        self._gc_disabled = False

    def on_training_step_end(self, model, data_batch, output_batch, loss, iteration=0):
        # Disable auto GC right after warm_up steps (after dataloader workers are forked),
        # instead of waiting until iteration == every_n * warm_up!
        if not self._gc_disabled and iteration >= self.warm:
            gc.disable()
            self._gc_disabled = True
            log.critical(f"Garbage collection disabled at iteration {iteration}")
        super().on_training_step_end(model, data_batch, output_batch, loss, iteration=iteration)

    def every_n_impl(self, trainer, model, data_batch, output_batch, loss, iteration):
        del trainer, model, data_batch, output_batch, loss
        self.counter += 1
        if self.counter < self.warm:
            return
        if self.counter == self.warm:
            gc.disable()
            log.critical("Garbage collection disabled")

        gc.collect(self.gc_level)
