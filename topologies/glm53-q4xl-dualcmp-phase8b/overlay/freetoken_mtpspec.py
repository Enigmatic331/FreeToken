"""Phase 4 production k=1 MTP speculative decoding overlay for GLM-5.3 UD-Q4_K_XL.

Enhancements over MTPSPEC3-overlay (2026-10-27):
- Removes brittle upstream sha256 file pins; verifies required hooks dynamically.
- Passes the active GGUF model path to MtpLayer (supports Q4XL blk.78 Q4_K/Q5_K).
- Supports sliding-window MTP context past 2,048 tokens (up to 512K), including chunked prefills.
- Adds lossless non-greedy speculative rejection sampling (temperature > 0, top_k, top_p)
  plus stop-string matching so Sembang interactive chat & reasoning work identically with MTP ON.
- Supports both file-toggle mode (FREETOKEN_GLM_MTP_SPEC + SPEC_ON) and always-on production
  mode (FREETOKEN_GLM_MTP_SPEC_ALWAYS_ON=1).
"""

from __future__ import annotations

import copy
import functools
import importlib.abc
import importlib.util
import json
import os
import sys
import time

DIR = os.environ.get("FREETOKEN_GLM_MTP_SPEC", "")
ALWAYS_ON = os.environ.get("FREETOKEN_GLM_MTP_SPEC_ALWAYS_ON", "0") == "1"
LOG_JSON = os.environ.get("FREETOKEN_GLM_MTP_SPEC_LOG", "0") == "1"
K2_PROBE_DIR = os.environ.get("FREETOKEN_GLM_MTP_K2_PROBE_OUT", "")
MTP_K_DEFAULT = max(1, min(2, int(os.environ.get("FREETOKEN_GLM_MTP_K", "2"))))
TAU1_DEFAULT = float(os.environ.get("FREETOKEN_GLM_MTP_K2_TAU1", "0.70"))
TAU2_DEFAULT = float(os.environ.get("FREETOKEN_GLM_MTP_K2_TAU2", "0.50"))
NG_TAU1_DEFAULT = float(os.environ.get("FREETOKEN_GLM_MTP_K2_NG_TAU1", "1.1"))
NG_TAU2_DEFAULT = float(os.environ.get("FREETOKEN_GLM_MTP_K2_NG_TAU2", "1.1"))
NG_RAW_GATE_DEFAULT = os.environ.get("FREETOKEN_GLM_MTP_K2_NG_RAW_GATE", "0") == "1"
ENABLED = bool(DIR) or ALWAYS_ON
BUF_ROWS = 8
MEMO_MAX, MEMO_BYTES = 256, 512 << 20
MAX_PREFILL_TAIL = 2048
PREFILL_HEAD_MEMO = max(0, int(os.environ.get("FREETOKEN_GLM_MTP_PREFILL_HEAD_MEMO", "64")))
REFUSED: list[str] = []
STATE = {
    "model_patched": False,
    "sched_patched": False,
    "mtp": None,
    "buf": None,
    "prefill_rows": {},
    "prefill_head": {},
    "keys": set(),
    "errors": 0,
    "memo": [],
    "verify_active": False,
    "verify_greedy": False,
    "verify_bs": 2,
    "verify_logits": None,
}
SPEC: dict[int, "SpecReq"] = {}


def _log(msg: str) -> None:
    print(f"[mtpspec-p4 pid={os.getpid()}] {msg}", file=sys.stderr, flush=True)


def spec_is_on() -> bool:
    if ALWAYS_ON:
        return True
    return bool(DIR) and os.path.exists(os.path.join(DIR, "SPEC_ON"))


def _get_k_cfg(max_graph_bs: int = 3, is_greedy: bool = True) -> tuple[int, float, float]:
    if is_greedy:
        k_max, tau1, tau2 = MTP_K_DEFAULT, TAU1_DEFAULT, TAU2_DEFAULT
    else:
        tau1, tau2 = NG_TAU1_DEFAULT, NG_TAU2_DEFAULT
        k_max = 1 if (tau1 > 1.0 or tau2 > 1.0) else MTP_K_DEFAULT
    if DIR:
        k2_path = os.path.join(DIR, "SPEC_K2")
        if os.path.exists(k2_path):
            try:
                with open(k2_path) as f:
                    parts = f.read().strip().split()
                if parts:
                    kv = int(parts[0])
                    if kv <= 1:
                        return 1, 1.0, 1.0
                    k_max = 2
                    if len(parts) > 1:
                        tau1 = float(parts[1])
                    if len(parts) > 2:
                        tau2 = float(parts[2])
            except (OSError, ValueError):
                pass
    k_cap = max(1, min(2, int(max_graph_bs) - 1)) if int(max_graph_bs) > 0 else 2
    return min(max(1, k_max), k_cap), tau1, tau2


def _filtered_compact(logits_1d, temperature: float, top_k: int, top_p: float):
    """Return ``(probs_cpu_or_gpu, idx_cpu_or_None)`` via single-sync 256-elem D2H CPU nucleus."""
    import torch

    x = logits_1d.float()
    if temperature > 0.0 and temperature != 1.0:
        x = x / float(temperature)
    if top_k is not None and 0 < int(top_k) < x.numel():
        kth = torch.topk(x, int(top_k)).values[-1]
        x = torch.where(x >= kth, x, torch.full_like(x, float("-inf")))
    n_v = x.numel()
    p_cut = float(top_p) if top_p is not None else 1.0
    k_lim = min(256, int(top_k)) if (top_k is not None and int(top_k) > 0) else 256
    k_fast = min(k_lim, n_v)
    if k_fast < n_v and p_cut <= 1.0:
        tl, ti = torch.topk(x, k_fast, sorted=True)
        lse = torch.logsumexp(x, dim=-1)
        tv_cpu = torch.exp(tl - lse).cpu()
        ti_cpu = ti.cpu()
        margin = 1e-5 if p_cut < 0.99999 else 0.0
        if float(tv_cpu.sum().item()) >= (p_cut + margin if p_cut < 1.0 else 0.99999):
            if p_cut < 1.0:
                cm = torch.cumsum(tv_cpu, dim=-1)
                rm = (cm - tv_cpu) >= p_cut
                rm[0] = False
                tv_cpu[rm] = 0.0
            tv_cpu.div_(tv_cpu.sum().clamp_min(1e-20))
            return tv_cpu, ti_cpu

    probs = torch.softmax(x, dim=-1)
    if p_cut < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cum_full = torch.cumsum(sorted_probs, dim=-1)
        remove = cum_full - sorted_probs >= p_cut
        remove[0] = False
        sorted_probs = torch.where(remove, torch.zeros_like(sorted_probs), sorted_probs)
        probs = torch.zeros_like(probs).scatter(0, sorted_idx, sorted_probs)
        probs = probs / probs.sum().clamp_min(1e-20)
    return probs, None


def filtered_probs(logits_1d, temperature: float, top_k: int, top_p: float):
    """Compute normalized fp32 sampling distribution for 1D logits on GPU."""
    import torch

    vals, idx = _filtered_compact(logits_1d, temperature, top_k, top_p)
    if idx is None:
        return vals
    return torch.zeros_like(logits_1d, dtype=torch.float32).scatter(
        0, idx.to(logits_1d.device), vals.to(logits_1d.device)
    )


def _sample_from_compact(vals, idx) -> tuple[int, float]:
    import torch

    j = int(torch.multinomial(vals, 1).item())
    tok = int(idx[j].item()) if idx is not None else j
    return tok, float(vals[j].item())


def _sample_drafts(
    mtp,
    x_last,
    pos_last: int,
    sampling_params,
    k_cfg: tuple[int, float, float] = (1, 1.0, 1.0),
    raw_gate: bool | None = None,
):
    import torch

    k_max, tau1, tau2 = k_cfg
    use_raw = NG_RAW_GATE_DEFAULT if raw_gate is None else bool(raw_gate)
    logits1, h_mtp1 = mtp.draft_logits_and_hidden(x_last, pos_last)
    if sampling_params.is_greedy:
        top1 = logits1.max(-1)
        d1 = int(top1.indices.item())
        c1 = float(torch.exp(top1.values - torch.logsumexp(logits1, -1)).item())
        meta1 = (None, 1.0)
    else:
        v1, i1 = _filtered_compact(logits1, sampling_params.temperature, sampling_params.top_k, sampling_params.top_p)
        d1, q_d1 = _sample_from_compact(v1, i1)
        if use_raw:
            l1 = logits1.float()
            c1 = float(torch.exp(l1[d1] - torch.logsumexp(l1, -1)).item())
        else:
            c1 = q_d1
        meta1 = ((v1, i1), q_d1)

    if k_max >= 2 and c1 >= tau1:
        logits2 = mtp.peek_draft_logits(h_mtp1.to(torch.bfloat16), d1, pos_last + 1)
        if sampling_params.is_greedy:
            top2 = logits2.max(-1)
            c2 = float(torch.exp(top2.values - torch.logsumexp(logits2, -1)).item())
            if c2 >= tau2:
                return [d1, int(top2.indices.item())], [meta1, (None, 1.0)]
        elif use_raw:
            l2 = logits2.float()
            top2_raw = l2.max(-1)
            c2 = float(torch.exp(top2_raw.values - torch.logsumexp(l2, -1)).item())
            if c2 >= tau2:
                v2, i2 = _filtered_compact(logits2, sampling_params.temperature, sampling_params.top_k, sampling_params.top_p)
                d2, q_d2 = _sample_from_compact(v2, i2)
                return [d1, d2], [meta1, ((v2, i2), q_d2)]
        else:
            v2, i2 = _filtered_compact(logits2, sampling_params.temperature, sampling_params.top_k, sampling_params.top_p)
            c2 = float(v2[0].item()) if i2 is not None else float(v2.max().item())
            if c2 >= tau2:
                d2, q_d2 = _sample_from_compact(v2, i2)
                return [d1, d2], [meta1, ((v2, i2), q_d2)]

    return [d1], [meta1]


def _sample_draft(mtp, x_last, pos_last: int, sampling_params):
    drafts, meta = _sample_drafts(mtp, x_last, pos_last, sampling_params, (1, 1.0, 1.0))
    return drafts[0], meta[0][0], meta[0][1]


def _sample_residual(v_ref, p_vals, p_idx, draft_probs) -> int:
    import torch

    if isinstance(draft_probs, tuple):
        q_vals, q_idx = draft_probs
    else:
        q_vals, q_idx = draft_probs, None

    if p_idx is not None and q_idx is not None:
        qv_cpu = q_vals.cpu() if q_vals.is_cuda else q_vals
        qi_cpu = q_idx.cpu() if q_idx.is_cuda else q_idx
        q_map = {int(t): float(p) for t, p in zip(qi_cpu.tolist(), qv_cpu.tolist()) if p > 0.0}
        q_aligned = torch.tensor([q_map.get(int(t), 0.0) for t in p_idx.tolist()], dtype=torch.float32)
        diff = (p_vals - q_aligned).clamp_min(0.0)
        s = float(diff.sum().item())
        t_res, _ = _sample_from_compact(diff / s if s > 1e-8 else p_vals, p_idx)
        return int(t_res)

    p_dense = (
        p_vals
        if p_idx is None
        else torch.zeros_like(v_ref, dtype=torch.float32).scatter(0, p_idx.to(v_ref.device), p_vals.to(v_ref.device))
    )
    q_dense = (
        q_vals.to(v_ref.device)
        if q_idx is None
        else torch.zeros_like(v_ref, dtype=torch.float32).scatter(0, q_idx.to(v_ref.device), q_vals.to(v_ref.device))
    )
    diff = (p_dense - q_dense).clamp_min(0.0)
    s = float(diff.sum().item())
    res_p = (diff / s) if s > 1e-8 else p_dense
    t_res, _ = _sample_from_compact(res_p, None)
    return int(t_res)


def verify_rejection_multi(
    v_logits,
    drafts: list[int],
    draft_meta: list[tuple],
    sp_params,
    finish_fn=None,
    L: int = 0,
) -> tuple[list[int], int, bool]:
    """Sequential lossless speculative rejection sampling for arbitrary k >= 1 drafts."""
    import random
    import torch

    emitted: list[int] = []
    n_acc = 0
    for j, d_j in enumerate(drafts):
        draft_probs, draft_q_d = draft_meta[j]
        pj_vals, pj_idx = _filtered_compact(v_logits[j], sp_params.temperature, sp_params.top_k, sp_params.top_p)
        if pj_idx is not None:
            pj_d = float(pj_vals[pj_idx == d_j].sum().item())
        else:
            pj_d = float(pj_vals[d_j].item())
        u = random.random() if pj_idx is not None else float(torch.rand((), device=pj_vals.device).item())
        if draft_q_d > 0.0 and u < min(1.0, pj_d / draft_q_d):
            emitted.append(int(d_j))
            n_acc += 1
            if finish_fn is not None and finish_fn(int(d_j), L + 2 + j):
                return emitted, n_acc, True
        else:
            t_res = _sample_residual(v_logits[j], pj_vals, pj_idx, draft_probs)
            emitted.append(t_res)
            stop = bool(finish_fn(t_res, L + 2 + j)) if finish_fn is not None else False
            return emitted, n_acc, stop

    pb_vals, pb_idx = _filtered_compact(v_logits[len(drafts)], sp_params.temperature, sp_params.top_k, sp_params.top_p)
    t_b, _ = _sample_from_compact(pb_vals, pb_idx)
    emitted.append(int(t_b))
    stop = bool(finish_fn(int(t_b), L + 2 + len(drafts))) if finish_fn is not None else False
    return emitted, n_acc, stop


def verify_rejection_step(v0, v1, draft: int, draft_probs, draft_q_d: float, sp_params):
    """Exact lossless speculative rejection test for k=1 non-greedy verification (CPU 256-elem fast path)."""
    emitted, n_acc, _ = verify_rejection_multi([v0, v1], [draft], [(draft_probs, draft_q_d)], sp_params)
    return (n_acc == 1), emitted[0], (emitted[1] if len(emitted) > 1 else -1)


class SpecReq:
    def __init__(self, drafts, alloc_end: int, draft_meta=None, draft_q_d: float = 1.0):
        if isinstance(drafts, int):
            self.drafts = [int(drafts)]
            self.draft_meta = [(draft_meta, float(draft_q_d))]
        else:
            self.drafts = [int(x) for x in drafts]
            self.draft_meta = list(draft_meta) if draft_meta is not None else [(None, 1.0)] * len(self.drafts)
        self.draft = self.drafts[0]
        self.alloc_end = int(alloc_end)
        self.active = True
        self.ready = False
        self.steps = self.k2_steps = self.accepts = self.accepts_1 = self.accepts_2 = 0
        self.tokens_emitted = self.fallback_steps = 0
        self.t_verify, self.t_verify_bs2, self.t_verify_bs3, self.t_draft, self.t_commit = [], [], [], [], []
        self.t_prefill_mtp = 0.0
        self.ctx = (-1, -1, -1, -1)
        self.k_cfg = (1, 1.0, 1.0)


def memo_restore(mtp, input_ids, pos0: int):
    """Restore cached prefix MTP latents when radix_cached > 0 and tail matches (supports first_cell >= 0)."""
    import torch

    if pos0 > 0:
        key = input_ids[:pos0].to("cpu", torch.int64)
        for idx in range(len(STATE["memo"]) - 1, -1, -1):
            fc, m_ids, m_lat, m_h = STATE["memo"][idx]
            if fc < pos0 and fc + m_h.shape[0] >= pos0 and m_ids.numel() >= pos0 and torch.equal(m_ids[:pos0], key):
                mtp.reset(fc)
                copy_len = pos0 - 1 - fc
                if copy_len > 0:
                    if copy_len > mtp.lat.shape[0]:
                        continue
                    mtp.lat[:copy_len].copy_(m_lat[:copy_len].to(mtp.lat.device))
                    if fc == 0:
                        mtp.sink_len = min(copy_len, mtp.sink.shape[0])
                        if mtp.sink_len > 0:
                            mtp.sink[: mtp.sink_len].copy_(mtp.lat[: mtp.sink_len])
                    mtp.win_start = fc
                    mtp.win_len = copy_len
                    mtp.n_cells = pos0 - 1
                if idx != len(STATE["memo"]) - 1:
                    STATE["memo"].append(STATE["memo"].pop(idx))
                return m_h[: pos0 - fc]
    mtp.reset(pos0)
    return None


def memo_save(mtp, ids, h) -> None:
    """Keep compact host memos (without sliding wrap-around) for radix prefix hits, including nonzero first_cell."""
    fc = int(mtp.first_cell)
    n = int(mtp.n_cells - fc)
    if (
        n <= 0
        or mtp.win_start != fc
        or mtp.win_len != n
        or n > mtp.lat.shape[0]
        or h.shape[0] < n
    ):
        return
    import torch

    ids = ids[: mtp.n_cells + 1].to("cpu", torch.int64).clone()
    memo = [
        m
        for m in STATE["memo"]
        if not (m[0] == fc and m[1].numel() <= ids.numel() and torch.equal(m[1], ids[: m[1].numel()]))
    ]
    memo.append((fc, ids, mtp.lat[:n].to("cpu").clone(), h[:n].to("cpu").clone()))
    while len(memo) > MEMO_MAX or (len(memo) > 1 and sum(m[3].numel() * m[3].element_size() for m in memo) > MEMO_BYTES):
        memo.pop(0)
    STATE["memo"] = memo


# ======================================================================== model side
def patch_model(mod, ctx_fn=None) -> bool:
    cls = getattr(mod, "GlmMoeDsaForCausalLM", None)
    if cls is None:
        REFUSED.append("GlmMoeDsaForCausalLM missing")
        _log("REFUSED: GlmMoeDsaForCausalLM missing")
        return False
    if ctx_fn is None:
        from freetoken.core import get_global_ctx as ctx_fn  # noqa: N813
    orig_prepare = cls.prepare_for_runtime

    @functools.wraps(orig_prepare)
    def prepare_for_runtime(self):
        norm = getattr(self.model, "norm", None)
        if norm is not None:
            import mtp_gpu

            head = getattr(self.lm_head, "weight", None)
            if getattr(self.lm_head, "_ggml_type", None) != mtp_gpu.Q8_0:
                REFUSED.append("lm_head not packed Q8_0")
                _log("REFUSED: lm_head is not packed Q8_0 (FREETOKEN_GLM_PACKED_TOP=1 required); no MTP")
                return orig_prepare(self)
            t0 = time.time()
            model_path = getattr(self, "_model_path", None) or mtp_gpu.GGUF_Q4XL
            g = mtp_gpu.Gguf(model_path)
            STATE["mtp"] = mtp_gpu.MtpLayer(head.device, g=g, head=(head, head.shape[1] // 34 * 32))
            _log(
                f"MTP Q4XL layer loaded on {head.device} in {time.time() - t0:.1f} s "
                f"(cpu experts {STATE['mtp'].cpu.num_threads} threads on "
                f"{STATE['mtp'].cpu.core_ids[0]}..{STATE['mtp'].cpu.core_ids[-1]})"
            )
            _wrap_norm(self, norm, ctx_fn)
        return orig_prepare(self)

    cls.prepare_for_runtime = prepare_for_runtime
    STATE["model_patched"] = True
    return True


def _wrap_norm(model, norm, ctx_fn) -> None:
    import torch

    orig = norm.forward

    @functools.wraps(orig)
    def forward(*args, **kwargs):
        out = orig(*args, **kwargs)
        try:
            h = out[0]
            batch = ctx_fn().batch
            mode = model.stage_graph.mode
            if batch.is_decode:
                capturing = torch.cuda.is_current_stream_capturing()
                if STATE["buf"] is None and not capturing:
                    STATE["buf"] = torch.empty(max(BUF_ROWS, h.shape[0]), h.shape[1], dtype=h.dtype, device=h.device)
                if STATE["buf"] is not None and h.shape[0] <= STATE["buf"].shape[0]:
                    STATE["buf"][: h.shape[0]].copy_(h)
                    if mode == "capture":
                        STATE["keys"].add(model.stage_graph.key)
            elif batch.is_prefill and mode is None:
                reqs = getattr(batch, "padded_reqs", None) or batch.reqs
                s0 = 0
                for r in reqs:
                    s1 = s0 + r.extend_len
                    if r.uid >= 0 and r.extend_len > 0:
                        tail = min(int(r.extend_len), MAX_PREFILL_TAIL)
                        old_cached = int(r.cached_len)
                        start_pos = old_cached + int(r.extend_len) - tail
                        STATE["prefill_rows"][r.uid] = (old_cached, start_pos, h[s1 - tail : s1].detach().clone())
                        if 0 <= old_cached < PREFILL_HEAD_MEMO and int(r.extend_len) > MAX_PREFILL_TAIL and PREFILL_HEAD_MEMO > 0:
                            head_n = min(PREFILL_HEAD_MEMO - old_cached, int(r.extend_len))
                            STATE["prefill_head"][r.uid] = (old_cached, h[s0 : s0 + head_n].detach().to("cpu").clone())
                            while len(STATE["prefill_head"]) > 8:
                                STATE["prefill_head"].pop(next(iter(STATE["prefill_head"])))
                    s0 = s1
                while len(STATE["prefill_rows"]) > 8:
                    STATE["prefill_rows"].pop(next(iter(STATE["prefill_rows"])))
        except Exception as exc:  # noqa: BLE001
            STATE["errors"] += 1
            if STATE["errors"] <= 5:
                _log(f"norm-wrapper error {type(exc).__name__}: {exc}")
        return out

    norm.forward = forward


# ======================================================================== scheduler side
def patch_scheduler(mod, check_pins: bool = False) -> bool:
    import torch
    from freetoken.core import Batch

    S = mod.Scheduler
    if not hasattr(S, "_schedule_next_batch") or not hasattr(S, "_forward"):
        REFUSED.append("Scheduler missing expected methods")
        _log("REFUSED: Scheduler missing expected methods")
        return False

    orig_init = S.__init__
    orig_schedule, orig_forward, orig_process, orig_process_msg, orig_free = (
        S._schedule_next_batch,
        S._forward,
        S._process_last_data,
        S._process_one_msg,
        S._free_req_resources,
    )
    ForwardInput = mod.ForwardInput
    mk_pos, mk_in, mk_wr = mod._make_positions, mod._make_input_tuple, mod._make_write_tuple

    @functools.wraps(orig_init)
    def __init__(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        sampler = getattr(self.engine, "sampler", None)
        if sampler is not None and not getattr(sampler, "_mtpspec_wrapped", False):
            orig_sample = sampler.sample

            @functools.wraps(orig_sample)
            def wrapped_sample(logits: torch.Tensor, sample_args):
                if STATE["verify_active"] and not STATE.get("verify_greedy", False):
                    STATE["verify_logits"] = logits[: STATE.get("verify_bs", 2)].float().clone()
                return orig_sample(logits, sample_args)

            sampler.sample = wrapped_sample
            sampler._mtpspec_wrapped = True

    def is_final(self) -> bool:
        plan = self.engine._glm_plan
        return plan is None or not plan.enabled or plan.is_last

    def bcast_i32_vec(self, vals: list[int]) -> list[int]:
        t = torch.tensor(vals, dtype=torch.int32, device=self.device)
        plan = self.engine._glm_plan
        if plan is not None and plan.enabled:
            t = self.engine._execution_comm.broadcast(t, plan.final_rank)
        return [int(x) for x in t.tolist()]

    def eligible(self, req) -> bool:
        sp = req.sampling_params
        return (
            sp.presence_penalty == 0.0
            and sp.frequency_penalty == 0.0
            and req.device_len + 2 < self.engine.max_seq_len
        )

    def free_extent(self, req, sp) -> None:
        if sp.alloc_end > req.cached_len and req.table_idx != -1:
            self.cache_manager._free(self.engine.page_table[req.table_idx, req.cached_len : sp.alloc_end].clone())
            sp.alloc_end = req.cached_len

    def release_all_spec_extents(self, *, deactivate: bool) -> None:
        for r in self.decode_manager.running_reqs:
            sp = SPEC.get(r.uid)
            if sp is not None:
                if deactivate and sp.active:
                    sp.active = False
                free_extent(self, r, sp)

    @functools.wraps(orig_schedule)
    def _schedule_next_batch(self):
        if self.prefill_manager.runnable:
            # Free unused speculative KV extents before prefill admission so PrefillAdder sees
            # exact available pages and no page can ever leak on prefill or fallback decode.
            # Keep sp.active intact until we confirm a prefill batch is actually admitted.
            release_all_spec_extents(self, deactivate=False)
            prefill_batch = self.prefill_manager.schedule_next_batch(self.prefill_budget)
            if prefill_batch is not None:
                # A real prefill will touch/overwrite the shared MtpLayer state; deactivate MTP
                # on any already-running decode requests (extents are already freed).
                release_all_spec_extents(self, deactivate=True)
                forward_input = self._prepare_batch(prefill_batch)
                self._report_prompt_admissions(prefill_batch)
                return forward_input
            # Prefill could not be admitted right now (e.g. max_running_requests full or KV full);
            # fall through to MTP-aware decode scheduling instead of dropping MTP.

        reqs = sorted(self.decode_manager.running_reqs, key=lambda r: r.uid)
        if len(reqs) == 1 and reqs[0].uid in SPEC:
            req, sp = reqs[0], SPEC[reqs[0].uid]
            if sp.active and not sp.ready:
                return None
            if (
                sp.active
                and not req.aborted
                and req.remain_len >= 2
                and req.device_len + 2 < self.engine.max_seq_len
                and self.engine.linear_state_pool is None
            ):
                return prepare_verify(self, req, sp)
            if sp.active:
                sp.active = False
            free_extent(self, req, sp)
            sp.fallback_steps += 1
        elif reqs:
            # Multi-request decode (len(reqs) >= 2): deactivate MTP and ensure all spare
            # speculative extents are freed before orig_schedule calls allocate_paged().
            release_all_spec_extents(self, deactivate=True)

        # Invariant: never call orig_schedule with any unreleased speculative extent.
        release_all_spec_extents(self, deactivate=False)
        return orig_schedule(self)

    def _req_k_cfg(self, remain_after: int, dev_len_after: int, is_greedy: bool) -> tuple[int, float, float]:
        gr = getattr(self.engine, "graph_runner", None)
        max_bs = getattr(gr, "max_graph_bs", 3) if gr is not None else 3
        k_max, tau1, tau2 = _get_k_cfg(max_bs if max_bs > 0 else 3, is_greedy=is_greedy)
        if k_max > 1 and (remain_after < 3 or dev_len_after + 3 >= self.engine.max_seq_len):
            k_max = 1
        return k_max, tau1, tau2

    def prepare_verify(self, req, sp):
        L = req.device_len - 1
        k = min(len(sp.drafts), req.remain_len - 1, self.engine.max_seq_len - req.device_len - 2)
        k = max(1, k)
        reqs_v = []
        for j in range(k + 1):
            cj = copy.copy(req)
            cj.cached_len, cj.device_len = L + j, L + j + 1
            reqs_v.append(cj)
        batch = Batch(reqs=reqs_v, phase="decode")
        self.cache_manager.maybe_free_swa_out_of_window([req], forward_iter=self._forward_iter + 1)
        start = max(sp.alloc_end, L)
        if L + k + 1 > start:
            tmp = copy.copy(req)
            tmp.cached_len, tmp.device_len = start, L + k + 1
            self.cache_manager.allocate_paged([tmp])
            sp.alloc_end = L + k + 1
        for j in range(k):
            self.token_pool[req.table_idx, L + 1 + j] = sp.drafts[j]
        self.engine.graph_runner.pad_batch(batch)
        self._forward_iter += 1
        req.decode_batch_idx += 1
        batch.positions = mk_pos(batch, self.device)
        input_mapping = mk_in(batch, self.device)
        write_mapping = mk_wr(batch, self.device)
        batch.out_loc = self.engine.page_table[input_mapping]
        batch.active_table_idx = input_mapping[0].view(-1)
        self.engine.attn_backend.prepare_metadata(batch)
        batch.spec_verify = (req, L, k)
        return ForwardInput(
            batch=batch,
            sample_args=self.engine.sampler.prepare(batch),
            input_tuple=input_mapping,
            write_tuple=write_mapping,
        )

    def finishing(self, req, tok: int, device_len_after: int) -> bool:
        return (not req.sampling_params.ignore_eos and tok in self.eos_token_ids) or device_len_after >= req.max_device_len

    @functools.wraps(orig_forward)
    def _forward(self, forward_input):
        sv = getattr(forward_input.batch, "spec_verify", None)
        if sv is None:
            out = orig_forward(self, forward_input)
            if forward_input.batch.is_prefill:
                spec_after_prefill(self, forward_input.batch, out)
            return out
        req, L, k_used = sv
        sp = SPEC[req.uid]
        batch = forward_input.batch
        timed = self.device.type == "cuda" and is_final(self)
        if timed:
            ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            ev0.record()
        tv = time.perf_counter()
        batch.input_ids = self.token_pool[forward_input.input_tuple]
        if self.toolcall_anchor_id is not None:
            self.cache_manager.snapshot_toolcall_anchor([req])
        STATE["verify_bs"] = int(batch.size)
        STATE["verify_logits"] = None
        STATE["verify_greedy"] = bool(req.sampling_params.is_greedy)
        STATE["verify_active"] = True
        try:
            fo = self.engine.forward_batch(batch, forward_input.sample_args)
        finally:
            STATE["verify_active"] = False
            STATE["verify_greedy"] = False
            STATE["verify_bs"] = 2
        self.token_pool[forward_input.write_tuple] = fo.next_tokens_gpu
        if timed:
            ev1.record()
        fo.copy_done_event.synchronize()
        if timed:
            ev1.synchronize()
        t_verify = ev0.elapsed_time(ev1) / 1e3 if timed else time.perf_counter() - tv

        tc = time.perf_counter()
        payload = [-1] * 8  # [n_emit, t0, t1, t2, n_acc, n_drafts, d1, d2]
        used_drafts = sp.drafts[:k_used]
        used_meta = sp.draft_meta[:k_used]
        if is_final(self):
            s_params = req.sampling_params
            v_logits = STATE["verify_logits"]
            STATE["verify_logits"] = None
            finish_fn = lambda tok, dlen: finishing(self, req, tok, dlen)
            if s_params.is_greedy or v_logits is None:
                tokens_cpu = [int(fo.next_tokens_cpu[j]) for j in range(k_used + 1)]
                emitted_local: list[int] = []
                n_acc = 0
                stop_local = False
                for j in range(k_used):
                    tok_j = tokens_cpu[j]
                    emitted_local.append(tok_j)
                    fin_j = finish_fn(tok_j, L + 2 + j)
                    if tok_j != used_drafts[j]:
                        stop_local = fin_j
                        break
                    n_acc += 1
                    if fin_j:
                        stop_local = True
                        break
                else:
                    tok_b = tokens_cpu[k_used]
                    emitted_local.append(tok_b)
                    stop_local = finish_fn(tok_b, L + 2 + k_used)
            else:
                emitted_local, n_acc, stop_local = verify_rejection_multi(
                    v_logits, used_drafts, used_meta, s_params, finish_fn=finish_fn, L=L
                )

            mtp, rows = STATE["mtp"], STATE["buf"]
            if getattr(sp, "_k2", None) is not None and not stop_local:
                sp._k2["h_gen"].append(rows[: len(emitted_local)].to("cpu").clone())
            td = time.perf_counter()
            nxt_drafts: list[int] = []
            if not stop_local:
                try:
                    n_em = len(emitted_local)
                    x = mtp.append(rows[:n_em], emitted_local, L)
                    dev_after = L + n_em + 1
                    rem_after = req.max_device_len - dev_after
                    k_cfg = _req_k_cfg(self, rem_after, dev_after, bool(s_params.is_greedy))
                    nxt_drafts, nxt_meta = _sample_drafts(mtp, x[-1], L + n_em - 1, s_params, k_cfg)
                    sp.draft_meta = nxt_meta
                except Exception as exc:  # noqa: BLE001
                    nxt_drafts = []
                    STATE["errors"] += 1
                    _log(f"decode MTP error uid {req.uid} {type(exc).__name__}: {exc}")
            sp.t_draft.append(time.perf_counter() - td)
            payload = [
                len(emitted_local),
                emitted_local[0],
                emitted_local[1] if len(emitted_local) > 1 else -1,
                emitted_local[2] if len(emitted_local) > 2 else -1,
                n_acc,
                len(nxt_drafts),
                nxt_drafts[0] if len(nxt_drafts) > 0 else -1,
                nxt_drafts[1] if len(nxt_drafts) > 1 else -1,
            ]

        n_emit, t0, t1, t2, n_acc, n_nxt, nd1, nd2 = bcast_i32_vec(self, payload)
        emitted = [t0, t1, t2][:n_emit]
        nxt_drafts = [d for d in (nd1, nd2)[: max(0, n_nxt)] if d >= 0]
        # Ensure all ranks' token_pool agrees with rejection-sampled emissions
        if not req.sampling_params.is_greedy:
            for j, tok_j in enumerate(emitted):
                self.token_pool[req.table_idx, L + 1 + j] = tok_j
        stop = finishing(self, req, emitted[-1], L + 1 + n_emit)
        req.cached_len, req.device_len = L + n_emit, L + n_emit + 1
        if stop or not nxt_drafts:
            sp.active = False
            if stop:
                self.decode_manager.remove_req(req)
        else:
            sp.drafts = nxt_drafts
            sp.draft = nxt_drafts[0]
            self.decode_manager.filter_reqs([req])
        sp.steps += 1
        if k_used == 2:
            sp.k2_steps += 1
        sp.accepts += int(n_acc)
        sp.accepts_1 += int(n_acc >= 1)
        sp.accepts_2 += int(n_acc >= 2)
        sp.tokens_emitted += n_emit
        sp.t_verify.append(t_verify)
        if k_used == 2:
            sp.t_verify_bs3.append(t_verify)
        else:
            sp.t_verify_bs2.append(t_verify)
        sp.t_commit.append(time.perf_counter() - tc)
        batch.spec_emitted = emitted
        return fo

    def spec_after_prefill(self, batch, out) -> None:
        from freetoken.core import Req as _Req

        on = spec_is_on()
        if len(batch.reqs) > 1:
            for req in batch.reqs:
                STATE["prefill_rows"].pop(req.uid, None)
                STATE["prefill_head"].pop(req.uid, None)
            return
        for i, req in enumerate(batch.reqs):
            if type(req) is not _Req or req.uid in SPEC or req.table_idx == -1:
                continue
            if not eligible(self, req) or not (on or is_final(self)):
                continue
            P = req.device_len - 1
            payload = [-1, -1, -1, -1]  # [n_drafts, d1, d2, first_cell]
            ctx = (P, -1, -1, -1)
            t0 = time.perf_counter()
            if is_final(self):
                try:
                    out.copy_done_event.synchronize()
                    x_p = int(out.next_tokens_cpu[i])
                    entry = STATE["prefill_rows"].pop(req.uid, None)
                    head_entry = STATE["prefill_head"].pop(req.uid, None)
                    if entry is not None:
                        old_cached, start_pos, rows = entry
                        ids = req.input_ids[start_pos + 1 : P].tolist() + [x_p]
                        mtp = STATE["mtp"]
                        if head_entry is not None and start_pos > 0:
                            h_cached, head = head_entry
                            head_end = h_cached + int(head.shape[0])
                            if P > head_end:
                                head_key = req.input_ids[:head_end].to("cpu", torch.int64)
                                covered = any(
                                    m[0] == 0 and m[3].shape[0] >= head_end and m[1].numel() >= head_end and torch.equal(m[1][:head_end], head_key)
                                    for m in STATE["memo"]
                                )
                                if not covered:
                                    if h_cached == 0:
                                        mtp.reset(0)
                                        mtp.append(head.to(rows.device), req.input_ids[1 : head_end + 1].tolist(), 0)
                                        memo_save(mtp, req.input_ids[: head_end + 1].to(torch.int64), head)
                                    else:
                                        h_pre_head = memo_restore(mtp, req.input_ids, h_cached)
                                        if h_pre_head is not None and mtp.first_cell == 0:
                                            mtp.append(h_pre_head[-1:].to(rows.device), [int(req.input_ids[h_cached])], h_cached - 1)
                                            mtp.append(head.to(rows.device), req.input_ids[h_cached + 1 : head_end + 1].tolist(), h_cached)
                                            memo_save(mtp, req.input_ids[: head_end + 1].to(torch.int64), torch.cat([h_pre_head, head]))
                        h_pre = None
                        if start_pos == old_cached and old_cached > 0:
                            h_pre = memo_restore(mtp, req.input_ids, old_cached)
                            if h_pre is not None:
                                mtp.append(h_pre[-1:].to(rows.device), [int(req.input_ids[old_cached])], old_cached - 1)
                        else:
                            mtp.reset(start_pos)
                        x = mtp.append(rows, ids, start_pos)
                        if start_pos == old_cached:
                            h_all = rows.to("cpu") if h_pre is None else torch.cat([h_pre, rows.to("cpu")])
                            memo_save(
                                mtp,
                                torch.cat([req.input_ids[:P].to(torch.int64), torch.tensor([x_p], dtype=torch.int64)]),
                                h_all,
                            )
                        ctx = (P, old_cached, mtp.first_cell, 0 if h_pre is None else int(h_pre.shape[0]))
                        if on:
                            gr = getattr(self.engine, "graph_runner", None)
                            max_bs = getattr(gr, "max_graph_bs", 3) if gr is not None else 3
                            base_cfg = _get_k_cfg(max_bs if max_bs > 0 else 3, is_greedy=bool(req.sampling_params.is_greedy))
                            k_cfg = _req_k_cfg(self, req.remain_len, req.device_len, bool(req.sampling_params.is_greedy))
                            drafts, d_meta = _sample_drafts(mtp, x[-1], P - 1, req.sampling_params, k_cfg)
                            payload = [
                                len(drafts),
                                drafts[0],
                                drafts[1] if len(drafts) > 1 else -1,
                                mtp.first_cell,
                            ]
                            sp_tmp = SpecReq(drafts, P, draft_meta=d_meta)
                            sp_tmp.k_cfg = base_cfg
                            if K2_PROBE_DIR and req.sampling_params.is_greedy and P <= 256:
                                sp_tmp._k2 = {
                                    "prompt_ids": req.input_ids[:P].to("cpu", torch.int64).clone(),
                                    "start_pos": start_pos,
                                    "h_prefill": rows.to("cpu").clone(),
                                    "h_gen": [],
                                }
                            STATE["_pending_sp"] = sp_tmp
                except Exception as exc:  # noqa: BLE001
                    payload = [-1, -1, -1, -1]
                    STATE.pop("_pending_sp", None)
                    STATE["errors"] += 1
                    _log(f"prefill MTP error uid {req.uid} {type(exc).__name__}: {exc}")
            if not on:
                STATE["prefill_rows"].pop(req.uid, None)
                STATE["prefill_head"].pop(req.uid, None)
                continue
            n_d, d1, d2, _ = bcast_i32_vec(self, payload)
            if n_d > 0 and d1 >= 0:
                drafts = [d1, d2] if (n_d >= 2 and d2 >= 0) else [d1]
                sp_obj = STATE.pop("_pending_sp", None) if is_final(self) else None
                if sp_obj is None:
                    sp_obj = SpecReq(drafts, P)
                sp_obj.t_prefill_mtp = time.perf_counter() - t0
                sp_obj.ctx = ctx
                SPEC[req.uid] = sp_obj
            elif is_final(self):
                STATE.pop("_pending_sp", None)

    @functools.wraps(orig_process)
    def _process_last_data(self, last_data):
        if last_data is None or getattr(last_data[0].batch, "spec_verify", None) is None:
            out = orig_process(self, last_data)
            if last_data is not None and last_data[0].batch.is_prefill:
                for r in last_data[0].batch.reqs:
                    if r.uid in SPEC:
                        SPEC[r.uid].ready = True
            return out
        from freetoken.message import DetokenizeMsg

        batch = last_data[0].batch
        last_data[1].copy_done_event.synchronize()
        req, _, _ = batch.spec_verify
        reply, finished, new_finished = [], False, set()
        if req in self.finished_reqs or req.table_idx == -1:
            return
        with self.cache_manager.lazy_free_region():
            if req.aborted:
                self.decode_manager.remove_req(req)
                self._free_req_resources(req)
                new_finished.add(req)
            else:
                for tok in batch.spec_emitted:
                    req.append_host(torch.tensor([tok], dtype=req.input_ids.dtype))
                    hit_length = req.input_ids.numel() >= req.max_device_len
                    hit_eos = not req.sampling_params.ignore_eos and tok in self.eos_token_ids
                    matched_stop = (
                        self._match_stop_str(req)
                        if not hit_eos and req.sampling_params.stop_strs
                        else None
                    )
                    finished = hit_length or hit_eos or matched_stop is not None
                    finish_reason = ("stop" if (hit_eos or matched_stop is not None) else "length") if finished else None
                    if tok == self.toolcall_anchor_id and req.toolcall_anchor_len is None and not finished:
                        req.toolcall_anchor_len = req.input_ids.numel()
                    reply.append(
                        DetokenizeMsg(
                            uid=req.uid,
                            next_token=tok,
                            finished=finished,
                            finish_reason=finish_reason,
                            matched_stop=matched_stop,
                            stop_strs=req.sampling_params.stop_strs or None,
                        )
                    )
                    if finished:
                        break
                if finished:
                    self.decode_manager.remove_req(req)
                    self._free_req_resources(req)
                    new_finished.add(req)
        self.finished_reqs = new_finished
        used, total = self._kv_usage_pages()
        mamba_slots, swa_tokens = self._mamba_slot_usage(), self._swa_token_usage()
        if reply:
            mem = self._gpu_mem_bytes()
            mamba_used, mamba_total = mamba_slots or (0, 0)
            swa_used, swa_total = swa_tokens or (0, 0)
            for m in reply:
                m.kv_used_pages, m.kv_total_pages, m.gpu_mem_bytes = used, total, mem
                m.mamba_used_slots, m.mamba_total_slots, m.swa_used_tokens, m.swa_total_tokens = (
                    mamba_used,
                    mamba_total,
                    swa_used,
                    swa_total,
                )
        self.status_reporter.report_batch(
            batch,
            running_reqs=len(self.decode_manager.running_reqs),
            queue_reqs=len(self.prefill_manager.pending_list),
            kv_used_pages=used,
            kv_total_pages=total,
            page_size=self.config.page_size,
            mamba_slots=mamba_slots,
            swa_tokens=swa_tokens,
        )
        self.send_result(reply)

    @functools.wraps(orig_process_msg)
    def _process_one_msg(self, msg):
        from freetoken.message import AbortBackendMsg

        if isinstance(msg, AbortBackendMsg) and self._last_data is not None:
            sv = getattr(self._last_data[0].batch, "spec_verify", None)
            if sv is not None and sv[0].uid == msg.uid:
                req_inflight = sv[0]
                tombstones = getattr(self, "_abort_tombstones", None)
                if tombstones is None:
                    tombstones = self._abort_tombstones = {}
                tombstones[msg.uid] = None
                while len(tombstones) > 65_536:
                    tombstones.pop(next(iter(tombstones)))
                req_to_free = self.prefill_manager.abort_req(msg.uid)
                req_to_free = req_to_free or self.decode_manager.abort_req(msg.uid)
                if req_to_free is not None:
                    if req_to_free.mm_items and self.engine.encoder_cache is not None:
                        self.engine.encoder_cache.release(
                            msg.uid, [item.hash for item in req_to_free.mm_items]
                        )
                    req_to_free.aborted = True
                else:
                    req_inflight.aborted = True
                self._pending_abort_acks.add(msg.uid)
                return
        return orig_process_msg(self, msg)

    @functools.wraps(orig_free)
    def _free_req_resources(self, req):
        STATE["prefill_head"].pop(req.uid, None)
        sp = SPEC.pop(req.uid, None)
        if sp is not None:
            free_extent(self, req, sp)
            if is_final(self):
                acc_rate = sp.accepts / max(sp.steps, 1)
                med_v = sorted(sp.t_verify)[len(sp.t_verify) // 2] * 1e3 if sp.t_verify else 0.0
                med_v2 = sorted(sp.t_verify_bs2)[len(sp.t_verify_bs2) // 2] * 1e3 if sp.t_verify_bs2 else None
                med_v3 = sorted(sp.t_verify_bs3)[len(sp.t_verify_bs3) // 2] * 1e3 if sp.t_verify_bs3 else None
                med_d = sorted(sp.t_draft)[len(sp.t_draft) // 2] * 1e3 if sp.t_draft else 0.0
                if sp.steps > 0:
                    _log(
                        f"uid={req.uid} steps={sp.steps} k2_steps={sp.k2_steps} a1={sp.accepts_1} a2={sp.accepts_2} "
                        f"emit={sp.tokens_emitted} ({acc_rate:.1%}) "
                        f"med_v2={f'{med_v2:.2f}' if med_v2 is not None else '-'}ms "
                        f"med_v3={f'{med_v3:.2f}' if med_v3 is not None else '-'}ms "
                        f"med_draft={med_d:.2f}ms fc={sp.ctx[2]} memo={sp.ctx[3]} greedy={req.sampling_params.is_greedy}"
                    )
                if DIR and (LOG_JSON or os.path.exists(os.path.join(DIR, "SPEC_LOG"))):
                    try:
                        rec = {
                            "uid": req.uid,
                            "pid": os.getpid(),
                            "greedy": bool(req.sampling_params.is_greedy),
                            "temperature": float(req.sampling_params.temperature),
                            "top_p": float(req.sampling_params.top_p),
                            "k_config": list(sp.k_cfg),
                            "steps": sp.steps,
                            "k2_steps": sp.k2_steps,
                            "accepts": sp.accepts,
                            "accepts_1": sp.accepts_1,
                            "accepts_2": sp.accepts_2,
                            "tokens_emitted": sp.tokens_emitted,
                            "fallback_steps": sp.fallback_steps,
                            "t_verify_ms": [round(1e3 * x, 3) for x in sp.t_verify],
                            "t_verify_bs2_ms": [round(1e3 * x, 3) for x in sp.t_verify_bs2],
                            "t_verify_bs3_ms": [round(1e3 * x, 3) for x in sp.t_verify_bs3],
                            "t_draft_ms": [round(1e3 * x, 3) for x in sp.t_draft],
                            "t_commit_ms": [round(1e3 * x, 3) for x in sp.t_commit],
                            "t_prefill_mtp_ms": round(1e3 * sp.t_prefill_mtp, 3),
                            "prompt_len": sp.ctx[0],
                            "radix_cached": sp.ctx[1],
                            "mtp_first_cell": sp.ctx[2],
                            "memo_cells": sp.ctx[3],
                            "output_len": int(req.input_ids.numel()),
                            "wall": time.time(),
                        }
                        os.makedirs(DIR, exist_ok=True)
                        p = os.path.join(DIR, f"spec-{os.getpid()}-uid{req.uid}.json")
                        with open(p + ".tmp", "w") as f:
                            json.dump(rec, f)
                        os.replace(p + ".tmp", p)
                    except OSError as exc:
                        _log(f"stats write failed uid {req.uid}: {exc}")
                k2 = getattr(sp, "_k2", None)
                if K2_PROBE_DIR and k2 is not None and k2["h_gen"]:
                    P = sp.ctx[0]
                    gen_ids = req.input_ids[P:].to("cpu", torch.int64).clone()
                    if gen_ids.numel() >= 128:
                        try:
                            os.makedirs(K2_PROBE_DIR, exist_ok=True)
                            kp = os.path.join(K2_PROBE_DIR, f"k2-uid{req.uid}.pt")
                            torch.save({
                                "prompt_ids": k2["prompt_ids"],
                                "gen_ids": gen_ids,
                                "start_pos": k2["start_pos"],
                                "h_prefill": k2["h_prefill"],
                                "h_gen": torch.cat(k2["h_gen"], dim=0),
                            }, kp)
                        except OSError as exc:
                            _log(f"k2 probe write failed uid {req.uid}: {exc}")
        return orig_free(self, req)

    S.__init__ = __init__
    S._schedule_next_batch, S._forward, S._process_last_data, S._process_one_msg, S._free_req_resources = (
        _schedule_next_batch,
        _forward,
        _process_last_data,
        _process_one_msg,
        _free_req_resources,
    )
    STATE["sched_patched"] = True
    return True


def patch_launch(mod) -> bool:
    orig = getattr(mod, "_hard_exit_failed_scheduler", None)
    if orig is None:
        return False

    @functools.wraps(orig)
    def _hard_exit_failed_scheduler(exc):
        try:
            import traceback

            print(
                f"[mtpspec-p4 pid={os.getpid()}] fatal scheduler error traceback:\n"
                + "".join(traceback.format_exception(exc)),
                file=sys.stderr,
                flush=True,
            )
        except Exception:  # noqa: BLE001
            pass
        return orig(exc)

    mod._hard_exit_failed_scheduler = _hard_exit_failed_scheduler
    return True


_PATCHERS = {
    "freetoken.models.glm_moe_dsa.model": lambda m: patch_model(m) and _log("model patched"),
    "freetoken.scheduler.scheduler": lambda m: patch_scheduler(m) and _log("scheduler patched"),
    "freetoken.server.launch": lambda m: patch_launch(m) and _log("launch patched"),
}


class _PatchingLoader(importlib.abc.Loader):
    def __init__(self, inner, fullname):
        self._inner, self._fullname = inner, fullname

    def create_module(self, spec):
        return self._inner.create_module(spec) if hasattr(self._inner, "create_module") else None

    def exec_module(self, module):
        self._inner.exec_module(module)
        _PATCHERS[self._fullname](module)


class _Finder(importlib.abc.MetaPathFinder):
    def __init__(self):
        self._busy: set[str] = set()

    def find_spec(self, fullname, path=None, target=None):
        if fullname not in _PATCHERS or fullname in self._busy:
            return None
        self._busy.add(fullname)
        try:
            spec = importlib.util.find_spec(fullname)
        finally:
            self._busy.discard(fullname)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _PatchingLoader(spec.loader, fullname)
        return spec


def install() -> None:
    if not ENABLED:
        return
    sys.meta_path.insert(0, _Finder())
    _log(f"installed (phase8b-mtpfix): always_on={ALWAYS_ON} dir={DIR!r}")
