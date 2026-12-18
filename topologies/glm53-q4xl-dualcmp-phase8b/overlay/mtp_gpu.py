"""Phase 4 MTP (NextN, blk.78) draft layer on GPU + CPU routed experts for GLM-5.3 UD-Q4_K_XL.

Supports:
- Dynamic GGUF blk.78 quant types (Q4_K/Q5_K in UD-Q4_K_XL, Q5_K/Q6_K in UD-Q5_K_XL)
- Sliding latent window with attention sinks so MTP works past 2,048 cells all the way to 512K context
- Raw draft logits for both greedy argmax and exact lossless non-greedy speculative sampling
"""

from __future__ import annotations

import os
import warnings

import numpy as np

np._core.multiarray._set_madvise_hugepage(False)
import torch

GGUF_Q4XL = os.environ.get("FREETOKEN_GLM_MTP_GGUF", "")
H, NOPE, ROPE, LORA, VDIM, HID = 64, 192, 64, 512, 256, 6144
EPS = 9.999999747378752e-06
THETA = 8_000_000.0
SM_SCALE = (NOPE + ROPE) ** -0.5
TOPE, SCALE_R, E = 8, 2.5, 256
Q8_0 = 8
SINK_CELLS = 64
WINDOW_CELLS = 2048
BUF_CAP = 4096


def rms(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    x = x.float()
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope_interleaved(x: torch.Tensor, pos: torch.Tensor, rot: int = ROPE, inv_freq: torch.Tensor | None = None) -> torch.Tensor:
    if inv_freq is None:
        inv_freq = 1.0 / (THETA ** (torch.arange(0, rot, 2, dtype=torch.float32, device=x.device) / rot))
    ang = pos.float()[:, None] * inv_freq[None, :]
    cos, sin = ang.cos(), ang.sin()
    shape = [x.shape[0]] + [1] * (x.ndim - 2) + [rot // 2]
    cos, sin = cos.view(shape), sin.view(shape)
    r = x[..., :rot]
    e, o = r[..., 0::2], r[..., 1::2]
    out = torch.empty_like(r)
    out[..., 0::2] = e * cos - o * sin
    out[..., 1::2] = e * sin + o * cos
    return torch.cat([out, x[..., rot:]], dim=-1)


def store_fp8(c: torch.Tensor) -> torch.Tensor:
    """Production FP8 latent (bf16-exact scales rounded up, single-RNE e4m3), decoded back to fp32."""
    n = c.shape[0]
    x = c.float().view(n, LORA // 128, 128)
    s = x.abs().amax(-1).clamp_min(1e-12) * (1.0 / 448.0)
    s = (((s.view(torch.int32) + 0xFFFF) >> 16) << 16).view(torch.float32)
    codes = (x / s[..., None]).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (codes.float() * s[..., None]).view(n, LORA)


class Gguf:
    def __init__(self, path: str = GGUF_Q4XL):
        from freetoken.models.gguf.reader import gguf_tensor_index

        self.path = path
        self.idx = gguf_tensor_index(path)

    def raw(self, name: str):
        info = self.idx[name]
        return np.asarray(info.data()), info

    def f32(self, name: str) -> torch.Tensor:
        buf, info = self.raw(name)
        assert info.ggml_type == 0, (name, info.ggml_type)
        return torch.from_numpy(buf.view(np.float32).copy()).view(*reversed(info.ne))

    def q8_packed(self, name: str, device, pad: bool = True) -> tuple[torch.Tensor, int]:
        """[rows, row_bytes] uint8 on ``device`` (+ ggml's MMQ tail pad), and K."""
        from freetoken.layers.quantization.ggml_types import pad_rows, row_bytes

        buf, info = self.raw(name)
        assert info.ggml_type == Q8_0, (name, info.ggml_type)
        k = int(info.ne[0])
        rows = int(np.prod(info.ne[1:]))
        rb = row_bytes(Q8_0, k)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            t = torch.from_numpy(buf.reshape(rows, rb))
        if pad:
            t = torch.cat([t, torch.zeros(pad_rows(k), rb, dtype=torch.uint8)])
        g = t.to(device)
        return g[:rows], k

    def q8_rows_host(self, name: str, rows: np.ndarray) -> torch.Tensor:
        """Dequantized fp32 rows of a Q8_0 matrix (host), e.g. embedding rows."""
        buf, info = self.raw(name)
        k = int(info.ne[0])
        blocks = np.asarray(buf).view(np.uint8).reshape(-1, k // 32, 34)[rows]
        d = blocks[..., :2].copy().view(np.float16).astype(np.float32)
        q = blocks[..., 2:].copy().view(np.int8).astype(np.float32)
        return torch.from_numpy((q * d).reshape(len(rows), k))


def build_cpu_executor(g: Gguf, device, workers: tuple[int, ...], coordinator: int):
    """Standalone production CpuMoeExecutor for blk.78's 256 routed experts (dynamic GGUF quant types)."""
    from types import SimpleNamespace

    from freetoken.layers.quantization.ggml_types import row_bytes
    from freetoken.moe.cpu_executor import CpuMoeExecutor, CpuPlacement

    gate, gi = g.raw("blk.78.ffn_gate_exps.weight")
    up, ui = g.raw("blk.78.ffn_up_exps.weight")
    down, di = g.raw("blk.78.ffn_down_exps.weight")
    I, Hk, n_e = int(gi.ne[1]), int(gi.ne[0]), int(gi.ne[2])
    gu_type = int(gi.ggml_type)
    dn_type = int(di.ggml_type)
    assert (Hk, I, n_e) == (HID, 2048, E) and gu_type == int(ui.ggml_type)
    rb_gu, rb_d = row_bytes(gu_type, HID), row_bytes(dn_type, I)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        gate_t = torch.from_numpy(gate.reshape(E, I, rb_gu))
        up_t = torch.from_numpy(up.reshape(E, I, rb_gu))
        down_t = torch.from_numpy(down.reshape(E, HID, rb_d))
    gate_up = torch.empty(E, 2 * I, rb_gu, dtype=torch.uint8)
    gate_up[:, :I].copy_(gate_t)
    gate_up[:, I:].copy_(up_t)
    cache = SimpleNamespace(
        quant_format="gguf",
        bank_sources={"gate_up": [gate_up], "down": [down_t]},
        num_layers=1,
        num_experts=E,
        decode_target="cpu",
        cpu_executor=None,
    )
    ex = CpuMoeExecutor(
        cache,
        top_k=TOPE,
        activation="silu",
        apply_router_weight_on_input=False,
        num_threads=len(workers),
        max_tokens=2,
        device=device,
        layer_formats=[("gguf", {"gate_up_type": gu_type, "down_type": dn_type})],
        placement=CpuPlacement(tuple(workers), coordinator, shared=True),
    )
    ex._mtp_banks = (gate_up, down_t, gate, up, down)
    return ex


class MtpLayer:
    """One request's MTP state (sink + sliding latent window) plus shared blk.78 weights."""

    def __init__(
        self,
        device,
        g: Gguf | None = None,
        head: tuple[torch.Tensor, int] | None = None,
        cpu_workers: tuple[int, ...] = tuple(range(56, 110)),
        cpu_coordinator: int = 111,
        routed: str = "cpu",
    ):
        from freetoken.kernel import ggml

        self.ggml, self.device = ggml, device
        self.g = g = g or Gguf()
        b = "blk.78"
        self.w = {
            n: g.q8_packed(f"{b}.{t}", device)
            for n, t in (
                ("eh", "nextn.eh_proj.weight"),
                ("q_a", "attn_q_a.weight"),
                ("q_b", "attn_q_b.weight"),
                ("kv_a", "attn_kv_a_mqa.weight"),
                ("o", "attn_output.weight"),
                ("sg", "ffn_gate_shexp.weight"),
                ("su", "ffn_up_shexp.weight"),
                ("sd", "ffn_down_shexp.weight"),
            )
        }
        kb, _ = g.q8_packed(f"{b}.attn_k_b.weight", device, pad=False)
        vb, _ = g.q8_packed(f"{b}.attn_v_b.weight", device, pad=False)
        self.w_uk = ggml.dequantize(kb, Q8_0, NOPE, torch.float32).view(H, LORA, NOPE).transpose(1, 2).contiguous()
        self.w_uv = ggml.dequantize(vb, Q8_0, LORA, torch.float32).view(H, VDIM, LORA).transpose(1, 2).contiguous()
        f = lambda n: g.f32(f"{b}.{n}").to(device)
        self.n = {
            "enorm": f("nextn.enorm.weight"),
            "hnorm": f("nextn.hnorm.weight"),
            "shn": f("nextn.shared_head_norm.weight"),
            "attn": f("attn_norm.weight"),
            "q_a": f("attn_q_a_norm.weight"),
            "kv_a": f("attn_kv_a_norm.weight"),
            "ffn": f("ffn_norm.weight"),
        }
        self.router = f("ffn_gate_inp.weight")
        self.bias = f("exp_probs_b.bias").bfloat16().float()
        self.head = head if head is not None else g.q8_packed("output.weight", device)
        self.routed = routed
        self.cpu = build_cpu_executor(g, device, cpu_workers, cpu_coordinator) if routed == "cpu" else None
        self.inv_freq = 1.0 / (THETA ** (torch.arange(0, ROPE, 2, dtype=torch.float32, device=device) / ROPE))
        self._pos1 = torch.empty(1, dtype=torch.long, device=device)
        emb_buf, emb_info = g.raw("token_embd.weight")
        self._emb_k = int(emb_info.ne[0])
        self._emb_blocks = np.asarray(emb_buf).view(np.uint8).reshape(-1, self._emb_k // 32, 34)
        self.sink = torch.zeros(SINK_CELLS, LORA + ROPE, dtype=torch.float32, device=device)
        self.lat = torch.zeros(BUF_CAP, LORA + ROPE, dtype=torch.float32, device=device)
        self.first_cell = 0
        self.n_cells = 0
        self.sink_len = 0
        self.win_start = 0
        self.win_len = 0
        self.stats = {"append_rows": 0, "drafts": 0}

    def mm(self, name: str, x: torch.Tensor) -> torch.Tensor:
        w, _ = self.w[name]
        return self.ggml.mul_mat(w, Q8_0, x.to(torch.bfloat16).contiguous()).float()

    def embed(self, ids) -> torch.Tensor:
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        blocks = self._emb_blocks[ids]
        d = blocks[..., :2].copy().view(np.float16).astype(np.float32)
        q = blocks[..., 2:].copy().view(np.int8).astype(np.float32)
        return torch.from_numpy((q * d).reshape(len(ids), self._emb_k)).to(self.device, non_blocking=True)

    def reset(self, first_cell: int = 0) -> None:
        fc = int(first_cell)
        self.first_cell = fc
        self.n_cells = fc
        self.sink_len = 0
        self.win_start = fc
        self.win_len = 0

    def _cell_x_and_lat(self, h_rows: torch.Tensor, next_ids, pos0: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute hidden state ``x`` and FP8-quantized latent row(s) without mutating window buffers."""
        n = int(h_rows.shape[0])
        if n == 0:
            raise ValueError("MTP append requires at least 1 row")
        e = self.embed(next_ids)
        pos = torch.arange(pos0, pos0 + n, device=self.device)
        e = torch.where((pos == 0)[:, None], torch.zeros_like(e), e)
        cat = torch.cat([rms(e, self.n["enorm"]), rms(h_rows.float(), self.n["hnorm"])], -1)
        x = self.mm("eh", cat)
        h1 = rms(x, self.n["attn"])
        kv = self.mm("kv_a", h1)
        c_kv = rms(kv[:, :LORA], self.n["kv_a"]).bfloat16()
        k_rope = rope_interleaved(kv[:, LORA:], pos, inv_freq=self.inv_freq).bfloat16()
        new_lat = torch.cat([store_fp8(c_kv), k_rope.float()], -1)
        return x, new_lat

    def append(self, h_rows: torch.Tensor, next_ids, pos0: int) -> torch.Tensor:
        """Append cells pos0 .. pos0+n-1 using sliding buffer (no 2048 ceiling)."""
        n = int(h_rows.shape[0])
        if pos0 != self.n_cells:
            raise ValueError(f"MTP cells must be appended in order: have {self.n_cells}, got pos0 {pos0}")
        x, new_lat = self._cell_x_and_lat(h_rows, next_ids, pos0)

        if self.first_cell == 0 and pos0 < SINK_CELLS:
            s_end = min(pos0 + n, SINK_CELLS)
            self.sink[pos0:s_end].copy_(new_lat[: s_end - pos0])
            self.sink_len = max(self.sink_len, s_end)

        if n >= BUF_CAP:
            keep = WINDOW_CELLS
            self.lat[:keep].copy_(new_lat[n - keep : n])
            self.win_start = pos0 + n - keep
            self.win_len = keep
        else:
            if self.win_len + n > BUF_CAP:
                keep = min(self.win_len, WINDOW_CELLS)
                self.lat[:keep].copy_(self.lat[self.win_len - keep : self.win_len].clone())
                self.win_start += self.win_len - keep
                self.win_len = keep
            self.lat[self.win_len : self.win_len + n].copy_(new_lat)
            self.win_len += n

        self.n_cells = pos0 + n
        self.stats["append_rows"] += n
        return x

    def _active_keys(self) -> torch.Tensor:
        if self.win_len <= WINDOW_CELLS:
            recent = self.lat[: self.win_len]
            r_start = self.win_start
        else:
            recent = self.lat[self.win_len - WINDOW_CELLS : self.win_len]
            r_start = self.win_start + (self.win_len - WINDOW_CELLS)
        if self.first_cell == 0 and self.sink_len > 0 and r_start > 0:
            s_take = min(self.sink_len, r_start)
            return torch.cat([self.sink[:s_take], recent], dim=0)
        return recent

    def _forward_from_x_keys(self, x_last: torch.Tensor, pos_last: int, keys: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Run MTP attention + MoE + head given ``x_last`` and ``keys``."""
        x = x_last.view(1, HID).float()
        h1 = rms(x, self.n["attn"])
        qa = rms(self.mm("q_a", h1), self.n["q_a"])
        q = self.mm("q_b", qa).view(1, H, NOPE + ROPE)
        self._pos1.fill_(pos_last)
        q_nope = torch.bmm(q[0, :, :NOPE].unsqueeze(1), self.w_uk).view(1, H, LORA)
        q_cat = torch.cat(
            [q_nope, rope_interleaved(q[..., NOPE:], self._pos1, inv_freq=self.inv_freq)], -1
        ).bfloat16().float()
        s = torch.matmul(q_cat[0], keys.t()).unsqueeze(0) * SM_SCALE
        p = torch.softmax(s, dim=-1)
        o_lat = torch.matmul(p[0], keys[:, :LORA]).unsqueeze(0)
        o = torch.bmm(o_lat[0].unsqueeze(1), self.w_uv).reshape(1, H * VDIM)
        x = x + self.mm("o", o)
        h2 = rms(x, self.n["ffn"])
        scores = torch.sigmoid(h2 @ self.router.T)
        ids = (scores + self.bias).topk(TOPE, dim=-1)[1]
        wts = scores.gather(-1, ids)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * SCALE_R
        pending = (
            self.cpu.decode_submit(
                0,
                h2.bfloat16().contiguous(),
                wts.float().contiguous(),
                ids.to(torch.int32).contiguous(),
            )
            if self.cpu is not None
            else None
        )
        shared = self.mm("sd", torch.nn.functional.silu(self.mm("sg", h2)) * self.mm("su", h2))
        routed = self.cpu.decode_sync(pending).float() if pending is not None else self.routed_ffn(h2, ids, wts)
        h_out = x + routed + shared
        y = rms(h_out, self.n["shn"])
        logits = self.ggml.mul_mat(self.head[0], Q8_0, y.bfloat16()).float()
        self.stats["drafts"] += 1
        return logits[0], h_out

    def draft_logits_and_hidden(self, x_last: torch.Tensor, pos_last: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute (fp32 [vocab] draft logits, pre-shn [1, HID] hidden state) from the last appended cell."""
        assert pos_last == self.n_cells - 1, (pos_last, self.n_cells)
        return self._forward_from_x_keys(x_last, pos_last, self._active_keys())

    def peek_draft_logits(self, h_mtp1: torch.Tensor, d1: int, pos1: int) -> torch.Tensor:
        """Zero-mutation second-token MTP draft logits chained from hypothetical `(h_mtp1, d1)` at `pos1`."""
        assert pos1 == self.n_cells, (pos1, self.n_cells)
        x2, new_lat = self._cell_x_and_lat(h_mtp1.view(1, HID), [int(d1)], pos1)
        if self.win_len < WINDOW_CELLS:
            recent = torch.cat([self.lat[: self.win_len], new_lat], dim=0)
            r_start = self.win_start
        else:
            keep_prev = WINDOW_CELLS - 1
            recent = torch.cat([self.lat[self.win_len - keep_prev : self.win_len], new_lat], dim=0)
            r_start = self.win_start + (self.win_len - keep_prev)
        if self.first_cell == 0 and self.sink_len > 0 and r_start > 0:
            s_take = min(self.sink_len, r_start)
            keys = torch.cat([self.sink[:s_take], recent], dim=0)
        else:
            keys = recent
        return self._forward_from_x_keys(x2[-1], pos1, keys)[0]

    def draft_logits(self, x_last: torch.Tensor, pos_last: int) -> torch.Tensor:
        """Compute fp32 [vocab] draft logits from the last appended cell."""
        return self.draft_logits_and_hidden(x_last, pos_last)[0]

    def draft(self, x_last: torch.Tensor, pos_last: int) -> tuple[int, float]:
        logits = self.draft_logits(x_last, pos_last)
        top = logits.max(-1)
        lse = torch.logsumexp(logits, -1)
        return int(top.indices.item()), float(torch.exp(top.values - lse).item())

    def routed_ffn(self, h2: torch.Tensor, ids: torch.Tensor, wts: torch.Tensor) -> torch.Tensor:
        if self.cpu is not None:
            return self.cpu.decode(
                0,
                h2.bfloat16().contiguous(),
                wts.float().contiguous(),
                ids.to(torch.int32).contiguous(),
            ).float()
        raise NotImplementedError(self.routed)
