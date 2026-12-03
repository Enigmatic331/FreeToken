"""Opt-in decode diagnostics for the offload MoE cache: a routed-expert trace and a
runtime control file for the hybrid fetch cap.

Both are off unless their environment variable is set, and both are host-side and
CUDA-graph-unsafe by design (the trace write is a per-layer device copy issued from
Python), so they are only meant for eager diagnostic runs.

``FREETOKEN_MOE_ROUTE_TRACE=<dir>`` records every batch-1 decode step's routed expert
ids per local MoE layer into a device ring and periodically saves
``<dir>/routes-rank<r>.npz``: ``ids`` [steps, layers, top_k] int16, ``uid`` [steps]
(request id of each step) and ``prefill`` [n, 2] (decode step index, prefill tokens) for
every prefill chunk, which invalidates the slots under the prefill staging buffer.

``FREETOKEN_MOE_HYBRID_CONTROL=<file>`` is re-read at each prefill; ``max_fetch=<n>``
replaces the hybrid fetch cap, ``async=0|1`` switches side-stream admission and
``reset_per_request=0|1`` starts each request from an empty expert cache,
``admit_window=<n>`` changes the graph-safe repeat-miss admission window, and
``idle_blocks=<n>`` retunes the idle-window copy grid width.
``pace_rate=<tok/s>`` / ``pace_tau=<s>`` retune the decode pacer for the following requests, so one loaded server can A/B fetch policies on identical
weights, cache sizes and requests. ``warm_wait_us=<n>`` switches the CPU pool's stage warm wait; ``task_timing_dump=<prefix>`` writes the CPU pool's recorded
task timings (``FREETOKEN_CPU_MOE_TASK_TIMING``) to ``<prefix>.rank<r>.json`` and restarts the record.
``cpu_prefill_tokens=<n>`` sets the CPU short-prefill cap (0 = off), at most the CPU pool's ``max_tokens``.
``profile_prefill=1`` profiles this rank's next prefill forward longer than the CPU short-prefill cap (one EP prefill
step) into ``prefill-profile-rank<r>.{txt,json}`` beside the control file; expert-only ranks are not profiled.
``ep_owned_routes=0|1`` switches this rank's GLM large-batch expert GEMMs between all-route and owned-route MMQ
(``FREETOKEN_GLM_EP_OWNED_ROUTES``); expert-only ranks have no cache to poll and keep the environment's setting.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import torch

from freetoken.utils import init_logger

logger = init_logger(__name__)


class MoeDecodeDiagnostics:
    def __init__(self, cache, rank: int, top_k: int, pacer=None) -> None:
        self.cache = cache
        self.rank = rank
        self.pacer = pacer
        self.trace_dir = os.environ.get("FREETOKEN_MOE_ROUTE_TRACE") or None
        self.control = os.environ.get("FREETOKEN_MOE_HYBRID_CONTROL") or None
        self._control_mtime: float | None = None
        self._dump_every = int(os.environ.get("FREETOKEN_MOE_ROUTE_TRACE_DUMP", "256"))
        self._uids: list[int] = []
        self._profile_steps = 0
        self._profiler = None
        self._profile_walls: list[float] = []
        self._prefill_profile = 0  # prefill forwards still to profile
        self._profiling_prefill = False
        self._prefills: list[tuple[int, int]] = []
        if self.trace_dir is not None:
            capacity = int(os.environ.get("FREETOKEN_MOE_ROUTE_TRACE_STEPS", "65536"))
            os.makedirs(self.trace_dir, exist_ok=True)
            cache.route_trace = torch.full(
                (capacity, cache.num_layers, top_k), -1, dtype=torch.int16, device=cache.device
            )
            cache.route_trace_pos = 0
            logger.info(
                "MoE route trace: rank=%d capacity=%d steps -> %s", rank, capacity, self.trace_dir
            )

    @property
    def enabled(self) -> bool:
        return self.trace_dir is not None or self.control is not None

    def before_forward(self, batch) -> None:
        if self._profiling_prefill:
            self._drop_prefill_profile()
        if batch.is_decode:
            if self._profile_steps and self._profiler is None:
                self._start_profile()
            if self._profiler is not None:
                torch.cuda.synchronize()
                self._t0 = time.perf_counter()
            return
        if self.control is not None:
            self._poll_control()
        rows = int(batch.input_ids.numel())
        long = not batch.is_decode and rows > getattr(self.cache, "cpu_prefill_tokens", 0)
        if self._prefill_profile and self._profiler is None and long:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._start_profile()
            self._profiling_prefill = True
            self._t0 = time.perf_counter()
        if self.trace_dir is not None:
            self._prefills.append((self.cache.route_trace_pos, int(batch.input_ids.numel())))

    def after_forward(self, batch) -> None:
        if self._profiling_prefill and not batch.is_decode:
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            self._profile_walls.append(time.perf_counter() - self._t0)
            self._profiling_prefill = False
            self._prefill_profile -= 1
            self._finish_profile("prefill-profile", f"prefill rows={int(batch.input_ids.numel())}")
            return
        if self._profiler is not None and batch.is_decode:
            torch.cuda.synchronize()
            self._profile_walls.append(time.perf_counter() - self._t0)
            self._profiler.step()
            if len(self._profile_walls) >= self._profile_steps:
                self._finish_profile("profile", "decode steps")
        cache = self.cache
        if self.trace_dir is None or not batch.is_decode or batch.size != 1:
            return
        if cache.route_trace_pos >= cache.route_trace.shape[0]:
            return
        cache.route_trace_pos += 1
        self._uids.append(int(batch.reqs[0].uid))
        if cache.route_trace_pos % self._dump_every == 0:
            self.dump()

    def dump(self) -> None:
        cache = self.cache
        n = cache.route_trace_pos
        path = os.path.join(self.trace_dir, f"routes-rank{self.rank}.npz")
        tmp = path + ".tmp.npz"
        np.savez(
            tmp,
            ids=cache.route_trace[:n].cpu().numpy(),
            uid=np.asarray(self._uids, dtype=np.int64),
            prefill=np.asarray(self._prefills, dtype=np.int64).reshape(-1, 2),
            pool_sizes=np.asarray(cache.pool_sizes, dtype=np.int64),
            pool_of_layer=np.asarray(cache.pool_of_layer, dtype=np.int64),
        )
        os.replace(tmp, path)

    def _start_profile(self) -> None:
        from torch.profiler import ProfilerActivity, profile

        self._profile_walls = []
        self._profiler = profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA])
        self._profiler.__enter__()

    def _drop_prefill_profile(self) -> None:
        """The profiled prefill raised before ``after_forward``: stop the profiler without writing a partial trace."""
        prof, self._profiler = self._profiler, None
        self._profiling_prefill = False
        prof.__exit__(None, None, None)
        logger.warning("MoE diagnostics: rank=%d dropped the profile of a prefill that did not finish", self.rank)

    def _finish_profile(self, name: str, what: str) -> None:
        prof, self._profiler = self._profiler, None
        prof.__exit__(None, None, None)
        out_dir = self.trace_dir or os.path.dirname(self.control)
        events = prof.key_averages()
        gpu_us = sum(e.self_device_time_total for e in events)
        kernels = sum(e.count for e in events if e.self_device_time_total > 0)
        walls = self._profile_walls
        with open(os.path.join(out_dir, f"{name}-rank{self.rank}.txt"), "w") as f:
            f.write(
                f"rank={self.rank} steps={len(walls)} wall_ms_per_step={1e3 * sum(walls) / len(walls):.3f} "
                f"gpu_busy_ms_per_step={gpu_us / 1e3 / len(walls):.3f} device_ops_per_step={kernels / len(walls):.1f}\n"
            )
            f.write(events.table(sort_by="self_device_time_total", row_limit=40))
            f.write("\n")
            f.write(events.table(sort_by="self_cpu_time_total", row_limit=25))
        prof.export_chrome_trace(os.path.join(out_dir, f"{name}-rank{self.rank}.json"))
        if name == "profile":
            self._profile_steps = 0
        logger.info("MoE diagnostics: rank=%d profiled %d %s", self.rank, len(walls), what)

    def _poll_control(self) -> None:
        try:
            mtime = os.stat(self.control).st_mtime
        except OSError:
            return
        if mtime == self._control_mtime:
            return
        self._control_mtime = mtime
        with open(self.control) as f:
            settings = dict(
                line.strip().split("=", 1) for line in f if "=" in line and not line.startswith("#")
            )
        if "max_fetch" in settings:
            value = int(settings["max_fetch"])
            if value < 0:
                raise ValueError(f"{self.control}: max_fetch must be non-negative, got {value}")
            self.cache.hybrid_max_fetch = value
            self.cache.hybrid_fetch_fraction = None
            logger.info("MoE hybrid control: rank=%d max_fetch=%d", self.rank, value)
        if "profile" in settings and int(settings["profile"]) > 0 and self._profiler is None:
            self._profile_steps = int(settings["profile"])
        if "profile_prefill" in settings and int(settings["profile_prefill"]) > 0 and self._profiler is None:
            self._prefill_profile = int(settings["profile_prefill"])
            logger.info("MoE hybrid control: rank=%d profiling the next %d long prefill(s)", self.rank, self._prefill_profile)
        if self.pacer is not None and ("pace_rate" in settings or "pace_tau" in settings):
            self.pacer.rate = float(settings.get("pace_rate", self.pacer.rate))
            self.pacer.tau = float(settings.get("pace_tau", self.pacer.tau))
            assert self.pacer.rate > 0 and self.pacer.tau > 0, (self.pacer.rate, self.pacer.tau)
            logger.info("MoE hybrid control: rank=%d pace_rate=%s pace_tau=%s", self.rank, self.pacer.rate, self.pacer.tau)
        if "reset_per_request" in settings:
            self.cache.reset_per_request = settings["reset_per_request"].strip() not in ("0", "false", "off", "")
            logger.info("MoE hybrid control: rank=%d reset_per_request=%s", self.rank, self.cache.reset_per_request)
        if "admit_window" in settings:
            value = int(settings["admit_window"])
            if value < 0:
                raise ValueError(f"{self.control}: admit_window must be non-negative, got {value}")
            self.cache.hybrid_admit_window.fill_(value)
            logger.info("MoE hybrid control: rank=%d admit_window=%d", self.rank, value)
        if "idle_blocks" in settings:
            value = int(settings["idle_blocks"])
            if value < 0:
                raise ValueError(f"{self.control}: idle_blocks must be non-negative, got {value}")
            self.cache.hybrid_async_idle_blocks = value
            logger.info("MoE hybrid control: rank=%d idle_blocks=%d", self.rank, value)
        executor = getattr(self.cache, "cpu_executor", None)
        if "warm_wait_us" in settings and executor is not None:
            executor.warm_wait_us = int(settings["warm_wait_us"])
            executor._ext.set_warm_wait_us(executor.warm_wait_us)
            logger.info("MoE hybrid control: rank=%d warm_wait_us=%d", self.rank, executor.warm_wait_us)
        if "task_timing_dump" in settings and executor is not None:
            path = f"{settings['task_timing_dump'].strip()}.rank{self.rank}.json"
            rows = executor._ext.task_timings()
            with open(path, "w") as f:
                json.dump({"rank": self.rank, "columns": ["layer", "num_tokens", "cpu_routes", "ns"], "rows": rows}, f)
            executor._ext.set_task_timing(int(os.getenv("FREETOKEN_CPU_MOE_TASK_TIMING", "0")))
            logger.info("MoE hybrid control: rank=%d wrote %d task timings to %s", self.rank, len(rows), path)
        if "cpu_prefill_tokens" in settings:
            value = int(settings["cpu_prefill_tokens"])
            limit = executor.max_tokens if executor is not None else 0
            if not 0 <= value <= limit:
                raise ValueError(f"{self.control}: cpu_prefill_tokens must be in [0, {limit}], got {value}")
            self.cache.cpu_prefill_tokens = value
            logger.info("MoE hybrid control: rank=%d cpu_prefill_tokens=%d", self.rank, value)
        if "ep_owned_routes" in settings:
            from freetoken.models.glm_moe_dsa import expert_tier

            expert_tier._OWNED_ROUTES = settings["ep_owned_routes"].strip() not in ("0", "false", "off", "")
            logger.info("MoE hybrid control: rank=%d ep_owned_routes=%s", self.rank, expert_tier._OWNED_ROUTES)
        if "async" in settings:
            value = settings["async"].strip() not in ("0", "false", "off", "")
            if not value and self.cache.hybrid_async:
                self.cache.drain_async_copies()
            self.cache.hybrid_async = value
            logger.info("MoE hybrid control: rank=%d async=%s", self.rank, value)


__all__ = ["MoeDecodeDiagnostics"]
