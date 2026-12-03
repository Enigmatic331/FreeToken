"""Teacher-forced hidden-state dumps for model-tier A/B of numerics changes (diagnostics only, default off).

``FREETOKEN_GLM_HIDDEN_DUMP=<dir>`` (read once at import): on the final pipeline stage, every prefill forward's
final-norm hidden states -- all positions, before the output head keeps only each request's last row -- are copied to
the host and saved per request with their positions and input token ids. A forward dumps only while ``<dir>/ON``
exists, so one diagnostic unit can dump its teacher-forced documents and then run timing probes with dumping off.
Decode and warm-up (uid < 0) batches never dump.

Two fresh-process runs of the same prompts (e.g. TF32 vs A1-X2 attention) are then compared offline position by
position: hidden-state error, and next-token distributions through the GGUF's Q8_0 output head on the CPU
(:func:`load_run`, :class:`Q8Head`, :func:`compare`). Pairing is by prompt (first position and leading tokens), never
by uid.
"""

from __future__ import annotations

import glob
import hashlib
import os
from dataclasses import dataclass

import torch

DIR = os.environ.get("FREETOKEN_GLM_HIDDEN_DUMP", "")
ACTIVE = bool(DIR)
_seq = 0


def _rank() -> int:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        return torch.distributed.get_rank()
    return 0


def dump_prefill(hidden: torch.Tensor, batch) -> int:
    """Save this prefill forward's final-norm rows ``hidden`` [T, H] per request; returns the files written.

    Rows are the requests' extends concatenated in ``padded_reqs`` order (the scheduler's ``_make_positions`` /
    ``input_mapping`` layout): ``r.extend_len`` rows each, at positions ``r.cached_len .. r.device_len - 1``.
    """
    global _seq
    if not ACTIVE or not batch.is_prefill or not os.path.exists(os.path.join(DIR, "ON")):
        return 0
    reqs = getattr(batch, "padded_reqs", None) or batch.reqs
    assert sum(r.extend_len for r in reqs) == hidden.shape[0], (hidden.shape, [r.extend_len for r in reqs])
    rank, written, s0 = _rank(), 0, 0
    for r in reqs:
        s1 = s0 + r.extend_len
        if r.uid >= 0:
            rec = {
                "uid": int(r.uid),
                "pos0": int(r.cached_len),
                "input_ids": batch.input_ids[s0:s1].to("cpu", torch.int32),
                "hidden": hidden[s0:s1].to("cpu", torch.bfloat16),
            }
            torch.save(rec, os.path.join(DIR, f"rank{rank}-{_seq:06d}-uid{r.uid}-pos{r.cached_len}.pt"))
            _seq += 1
            written += 1
        s0 = s1
    return written


# ---------------------------------------------------------------- offline comparison (CPU)
@dataclass
class Prompt:
    uid: int
    positions: torch.Tensor  # [n] int64, contiguous from pos0
    input_ids: torch.Tensor  # [n] int64
    hidden: torch.Tensor  # [n, H] bf16


def load_run(path: str, lead: int = 256) -> dict[tuple, Prompt]:
    """One run's dumps, chunks of a request joined in position order and keyed by (first position, hash of its
    first ``lead`` tokens, repeat index) so two runs pair by prompt; repeats of a prompt pair in uid order."""
    chunks: dict[int, list] = {}
    for f in sorted(glob.glob(os.path.join(path, "rank*-uid*-pos*.pt"))):
        rec = torch.load(f, weights_only=True)
        chunks.setdefault(rec["uid"], []).append(rec)
    out: dict[tuple, Prompt] = {}
    for uid in sorted(chunks):
        recs = sorted(chunks[uid], key=lambda r: r["pos0"])
        pos = torch.cat([torch.arange(r["pos0"], r["pos0"] + r["input_ids"].numel()) for r in recs])
        if not torch.equal(pos, torch.arange(int(pos[0]), int(pos[0]) + pos.numel())):
            raise ValueError(f"uid {uid}: dumped positions are not contiguous")
        ids = torch.cat([r["input_ids"] for r in recs]).long()
        p = Prompt(uid, pos, ids, torch.cat([r["hidden"] for r in recs]))
        digest = hashlib.sha1(ids[:lead].numpy().tobytes()).hexdigest()[:16]
        n = 0
        while (int(pos[0]), digest, n) in out:
            n += 1
        out[(int(pos[0]), digest, n)] = p
    return out


class DenseHead:
    """An output head from a dense [vocab, hidden] matrix (tests, or an already dequantized head)."""

    def __init__(self, weight: torch.Tensor):
        self.weight = weight.float()

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        return h.float() @ self.weight.T


class Q8Head:
    """The GGUF's Q8_0 ``output.weight`` (34-byte blocks: fp16 scale + 32 int8), dequantized to fp32 lazily in row
    blocks; ``cache`` keeps the dequantized blocks (3.8 GB for GLM-5.3) so later chunks skip the decode."""

    def __init__(self, raw, vocab: int, hidden: int, block_rows: int = 8192, cache: bool = True):
        import numpy as np

        self.raw = np.asarray(raw, dtype=np.uint8).reshape(vocab, hidden // 32, 34)
        self.vocab, self.hidden, self.block_rows = vocab, hidden, block_rows
        self._blocks: dict | None = {} if cache else None

    @classmethod
    def from_gguf(cls, path: str, name: str = "output.weight") -> "Q8Head":
        from freetoken.models.gguf.reader import gguf_tensor_index

        info = gguf_tensor_index(path)[name]
        if info.ggml_type != 8:
            raise ValueError(f"{name} is ggml type {info.ggml_type}, not Q8_0")
        hidden, vocab = info.ne
        return cls(info.data(), vocab, hidden)

    def rows(self, lo: int, hi: int) -> torch.Tensor:
        # Decoded with torch, not numpy: numpy madvises large arrays as huge pages, and on a host with hundreds of GB
        # pinned every such fault stalls in direct compaction (one 8192-row block took > 5 min of kernel time,
        # against 0.33 s here).
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)  # a read-only memmap: torch only reads it
            blk = torch.from_numpy(self.raw[lo:hi])
        d = blk[..., :2].contiguous().view(torch.float16).float()
        q = blk[..., 2:].contiguous().view(torch.int8).float()
        return (d * q).reshape(hi - lo, self.hidden)

    def logits(self, h: torch.Tensor) -> torch.Tensor:
        h = h.float()
        out = torch.empty(h.shape[0], self.vocab)
        for lo in range(0, self.vocab, self.block_rows):
            hi = min(lo + self.block_rows, self.vocab)
            if self._blocks is None:
                w = self.rows(lo, hi)
            elif (w := self._blocks.get(lo)) is None:
                w = self._blocks[lo] = self.rows(lo, hi)
            out[:, lo:hi] = h @ w.T
        return out


def _stats(x: torch.Tensor) -> dict:
    x = x.double()
    if x.numel() == 0:
        return {"mean": float("nan"), "p99": float("nan"), "max": float("nan")}
    return {"mean": x.mean().item(), "p99": torch.quantile(x, 0.99).item(), "max": x.max().item()}


def compare(run_a: dict, run_b: dict, head, stride: int = 1, chunk: int = 256) -> dict:
    """Per paired prompt, on the positions both runs dumped: hidden-state rel-RMS error and cosine, and on every
    ``stride``-th position KL(a || b) of the next-token distribution, top-1 agreement and |delta logprob| of the
    actual next token (positions whose next token is in the dump). Unpaired prompts are listed, not compared."""
    res = {"prompts": {}, "unpaired_a": [str(k) for k in run_a if k not in run_b],
           "unpaired_b": [str(k) for k in run_b if k not in run_a]}
    all_kl, all_top, all_dlp = [], [], []
    for key in sorted(k for k in run_a if k in run_b):
        a, b = run_a[key], run_b[key]
        lo = max(int(a.positions[0]), int(b.positions[0]))
        hi = min(int(a.positions[-1]), int(b.positions[-1])) + 1
        ia, ib = slice(lo - int(a.positions[0]), hi - int(a.positions[0])), slice(lo - int(b.positions[0]), hi - int(b.positions[0]))
        if not torch.equal(a.input_ids[ia], b.input_ids[ib]):
            raise ValueError(f"{key}: the two runs saw different tokens")
        ha, hb = a.hidden[ia].float(), b.hidden[ib].float()
        ids = a.input_ids[ia]
        rel = ((ha - hb).norm() / ha.norm()).item()
        cos = torch.nn.functional.cosine_similarity(ha, hb, dim=-1)
        sel = torch.arange(0, hi - lo, stride)
        kl, top, dlp = [], [], []
        for c in range(0, sel.numel(), chunk):
            s = sel[c:c + chunk]
            la, lb = torch.log_softmax(head.logits(ha[s]), -1), torch.log_softmax(head.logits(hb[s]), -1)
            kl.append((la.exp() * (la - lb)).sum(-1).clamp_min(0))
            top.append(la.argmax(-1) == lb.argmax(-1))
            nxt = s < hi - lo - 1
            if nxt.any():
                t = ids[s[nxt] + 1]
                dlp.append((la[nxt].gather(1, t[:, None]) - lb[nxt].gather(1, t[:, None])).abs().squeeze(1))
        kl, top = torch.cat(kl), torch.cat(top)
        dlp = torch.cat(dlp) if dlp else torch.empty(0)
        all_kl.append(kl), all_top.append(top), all_dlp.append(dlp)
        res["prompts"][str(key)] = {
            "uid_a": a.uid, "uid_b": b.uid, "positions": hi - lo, "sampled": int(sel.numel()),
            "hidden_rel_rms": rel, "cos_min": cos.min().item(), "cos_mean": cos.mean().item(),
            "kl": _stats(kl), "top1_agree": top.float().mean().item(), "dlogp_next": _stats(dlp),
        }
    if all_kl:
        res["all"] = {"kl": _stats(torch.cat(all_kl)), "top1_agree": torch.cat(all_top).float().mean().item(),
                      "dlogp_next": _stats(torch.cat(all_dlp)), "prompts": len(all_kl)}
    return res
