"""SmolVLA option executors: HuggingFaceVLA/smolvla_libero, LIBERO 2 cameras, lerobot 0.4.4.

The robot runs everything before the split, the edge everything after it.

  id  option   robot sends                                           edge runs
  0   raw      2 camera images 256x256x3 uint8 + state + language ids  prep, vision, connector, prefix, KV fill, denoise
  1   vision   SigLIP vision hidden states, FP32*                     connector, prefix, KV fill, denoise
  2   prefix   image tokens after the connector, FP32*                prefix, KV fill, denoise
  3   prefix4  image tokens, 4-bit per channel, nibble-packed         dequantize, prefix, KV fill, denoise
  4   kv       VLM KV cache over the prefix, bf16                     denoise

Precision: the policy runs its VLM and action expert in bfloat16 (the lerobot default for this checkpoint; the
projections are FP32). The profile counts the vision and prefix packets as FP32 (4 bytes per value) and the KV cache
in its own bfloat16, so the framework sends exactly that: vision hidden states and image tokens upcast to FP32
(lossless; the edge casts them back), the KV cache as bfloat16. A bfloat16 vision / prefix packet would be half the
size; using it means a new profile and policy.

Every request returns the action chunk (chunk_size x 7, the policy's normalized action units) from 10 denoising
steps whose noise is seeded with the frame uid, so all options of one frame start from the same noise and their
actions can be compared directly. Both endpoints use the same per-channel prefix ranges.

Payloads use a small tensor container (``pack`` / ``unpack``): count, then per tensor name, dtype and shape,
then the data, each aligned to 8 bytes. Its overhead is under 200 B per packet.
"""
from __future__ import annotations

import math
import struct
import time
from pathlib import Path

import numpy as np
import torch

from scf.registry import Model, Option

MODEL_ID = "HuggingFaceVLA/smolvla_libero"
CLIP = Path(__file__).resolve().parents[1] / "profiles" / "smolvla_clip.npz"
LEVELS = 16
IMAGE_KEYS = ("observation.images.image", "observation.images.image2")
ACTION_DIM = 7
FRAMES = Path("runs/cache/smolvla_frames.npz")

# ---- tensor container -----------------------------------------------------------------------
_DT = {0: torch.uint8, 1: torch.int16, 2: torch.float32, 3: torch.bool, 4: torch.int64, 5: torch.bfloat16}
_CODE = {v: k for k, v in _DT.items()}


def _pad8(n: int) -> int:
    return -n % 8


def pack(tensors: dict[str, torch.Tensor]) -> bytes:
    head = [struct.pack("!H", len(tensors))]
    data = []
    for name, t in tensors.items():
        t = t.detach().contiguous().cpu()
        n = name.encode()
        head.append(struct.pack(f"!B{len(n)}sBB{t.ndim}I", len(n), n, _CODE[t.dtype], t.ndim, *t.shape))
        raw = (t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy().tobytes()
        data.append(raw + b"\0" * _pad8(len(raw)))
    h = b"".join(head)
    return h + b"\0" * _pad8(len(h)) + b"".join(data)


def unpack(blob: bytes) -> dict[str, torch.Tensor]:
    buf = bytearray(blob)  # writable, so torch.frombuffer does not warn; one copy
    (n,) = struct.unpack_from("!H", buf, 0)
    off, metas = 2, []
    for _ in range(n):
        ln = buf[off]
        name = bytes(buf[off + 1:off + 1 + ln]).decode()
        off += 1 + ln
        code, nd = buf[off], buf[off + 1]
        shape = struct.unpack_from(f"!{nd}I", buf, off + 2)
        off += 2 + 4 * nd
        metas.append((name, _DT[code], shape))
    off += _pad8(off)
    out = {}
    for name, dt, shape in metas:
        count = math.prod(shape)
        size = count * torch.empty((), dtype=dt).element_size()
        out[name] = torch.frombuffer(buf, dtype=dt, count=count, offset=off).view(shape) if count else torch.empty(shape, dtype=dt)
        off += size + _pad8(size)
    if off != len(buf):
        raise ValueError(f"tensor container: {len(buf) - off} trailing bytes")
    return out


def pack4(q: torch.Tensor) -> torch.Tensor:
    """int levels 0..15 -> uint8 nibbles (2 per byte), on the device; the caller copies to CPU bytes."""
    q = q.reshape(-1).to(torch.uint8)
    if q.numel() % 2:
        q = torch.cat([q, q.new_zeros(1)])
    return (q[0::2] & 0xF) | (q[1::2] << 4)


def unpack4(b: torch.Tensor, shape) -> torch.Tensor:
    q = torch.stack([b & 0xF, b >> 4], dim=1).reshape(-1)[: math.prod(shape)]
    return q.reshape(shape)


# ---- the model stages (one code path for robot and edge) ------------------------------------
class _Stages:
    def __init__(self, device: str):
        from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        self.device = torch.device(device)
        self.policy = SmolVLAPolicy.from_pretrained(MODEL_ID).to(self.device).eval()
        self.flow = self.policy.model
        self.vlm = self.flow.vlm_with_expert.get_vlm_model()
        clip = np.load(CLIP)
        self.lo = torch.from_numpy(clip["lo"]).to(self.device)
        self.hi = torch.from_numpy(clip["hi"]).to(self.device)
        self.scale = (self.hi - self.lo).clamp_min(1e-8) / (LEVELS - 1)
        self.sync = torch.cuda.synchronize if self.device.type == "cuda" else (lambda: None)

    def batch(self, images: torch.Tensor, state: torch.Tensor, tokens: torch.Tensor) -> dict:
        """uint8 [2,256,256,3] + state [8] + language ids [n] -> the lerobot batch after its preprocessor."""
        b = {k: images[i].permute(2, 0, 1)[None].float() / 255 for i, k in enumerate(IMAGE_KEYS)}
        b["observation.state"] = state[None].float()
        b["observation.language.tokens"] = tokens[None].long()
        b["observation.language.attention_mask"] = torch.ones(1, tokens.numel(), dtype=torch.bool, device=tokens.device)
        return b

    def prep(self, b: dict):
        """= policy._get_action_chunk before sample_actions (n_obs_steps 1: the queues hold only actions)."""
        self.policy.reset()
        b = self.policy._prepare_batch(dict(b))
        images, img_masks = self.policy.prepare_images(b)
        state = self.policy.prepare_state(b)
        return images, img_masks, b["observation.language.tokens"], b["observation.language.attention_mask"], state

    def vision(self, images):
        dt = self.vlm.vision_model.dtype
        return [self.vlm.vision_model(pixel_values=x.to(dtype=dt), patch_attention_mask=None).last_hidden_state for x in images]

    def connect(self, hidden):
        out = []
        for h in hidden:
            e = self.vlm.connector(h)
            out.append(e * torch.tensor(e.shape[-1] ** 0.5, dtype=e.dtype, device=e.device))
        return out

    def prefix(self, embs, img_masks, lang_tokens, lang_masks, state) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Same layout as VLAFlowMatching.embed_prefix with the image embeddings given."""
        from lerobot.policies.smolvla.modeling_smolvla import pad_tensor

        flow = self.flow
        parts, pad_masks, att = [], [], []

        def special(token):
            tok = flow.vlm_with_expert.embed_language_tokens(token.to(self.device)).unsqueeze(0)
            parts.append(tok)
            pad_masks.append(torch.ones_like(tok[:, :, 0], dtype=torch.bool))
            att.extend([0] * tok.shape[1])

        for e, m in zip(embs, img_masks, strict=True):
            if flow.add_image_special_tokens:
                special(flow.global_image_start_token)
            parts.append(e)
            pad_masks.append(m[:, None].expand(e.shape[0], e.shape[1]))
            att.extend([0] * e.shape[1])
            if flow.add_image_special_tokens:
                special(flow.image_end_token)
        lang = flow.vlm_with_expert.embed_language_tokens(lang_tokens)
        parts.append(lang * math.sqrt(lang.shape[-1]))
        pad_masks.append(lang_masks)
        att.extend([0] * lang.shape[1])
        s = flow.state_proj(state)
        s = s[:, None, :] if s.ndim == 2 else s
        parts.append(s)
        pad_masks.append(torch.ones(s.shape[0], s.shape[1], dtype=torch.bool, device=s.device))
        att.extend([1] * s.shape[1])
        embs_ = torch.cat(parts, dim=1)
        pads = torch.cat(pad_masks, dim=1)
        atts = torch.tensor(att, dtype=torch.bool, device=pads.device)[None, :]
        if pads.shape[1] < flow.prefix_length:
            embs_ = pad_tensor(embs_, flow.prefix_length, pad_value=0)
            pads = pad_tensor(pads, flow.prefix_length, pad_value=0)
            atts = pad_tensor(atts, flow.prefix_length, pad_value=0)
        return embs_, pads, atts.expand(embs_.shape[0], -1)

    def kvfill(self, embs, pads, atts) -> dict:
        from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks

        m2 = make_att_2d_masks(pads, atts)
        pos = torch.cumsum(pads, dim=1) - 1
        _, kv = self.flow.vlm_with_expert.forward(attention_mask=m2, position_ids=pos, past_key_values=None,
                                                  inputs_embeds=[embs, None], use_cache=self.flow.config.use_cache,
                                                  fill_kv_cache=True)
        return kv

    def denoise(self, pads, kv, uid: int) -> torch.Tensor:
        cfg = self.flow.config
        n = cfg.num_steps
        x = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=torch.Generator(device=self.device).manual_seed(uid),
                        device=self.device)
        for step in range(n):
            t = torch.tensor(1.0 - step / n, dtype=torch.float32, device=self.device).expand(1)
            x = x + (-1.0 / n) * self.flow.denoise_step(x_t=x, prefix_pad_masks=pads, past_key_values=kv, timestep=t)
        return x[:, :, :ACTION_DIM]

    def side(self, img_masks, lang_tokens, state8) -> dict:
        return {"imask": torch.cat(img_masks).to(torch.bool), "tok": lang_tokens[0].to(torch.int16), "state": state8}


def load_frames(path: str | Path = FRAMES, limit: int | None = None) -> list[tuple[int, None, dict]]:
    """Observations: [(uid, None, {images, state, tokens})]."""
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k][:limit] for k in ("images", "state", "tokens", "n_lang")}
    n = len(z["images"])
    return [(i, None, {"images": z["images"][i], "state": z["state"][i], "tokens": z["tokens"][i, : z["n_lang"][i]]})
            for i in range(n)]


class RobotSmolVLA:
    def __init__(self, model: Model, device: str = "cuda"):
        self.model = model
        self.s = _Stages(device)

    def samples(self, data: str | None, limit: int | None):
        return load_frames(data or FRAMES, limit)

    @torch.inference_mode()
    def run(self, o: Option, obs: dict, uid: int) -> tuple[bytes | None, None, dict]:
        s, kind = self.s, o.spec["kind"]
        t0 = time.perf_counter()
        if kind == "raw":
            blob = pack({"img": torch.from_numpy(obs["images"]), "state": torch.from_numpy(obs["state"]),
                         "tok": torch.from_numpy(obs["tokens"]).to(torch.int16)})
            return blob, None, {"robot_ms": (time.perf_counter() - t0) * 1e3}
        dev = s.device
        b = s.batch(torch.from_numpy(obs["images"]).to(dev), torch.from_numpy(obs["state"]).to(dev),
                    torch.from_numpy(obs["tokens"]).to(dev))
        images, img_masks, tok, lmask, state = s.prep(b)
        side = s.side(img_masks, tok, torch.from_numpy(obs["state"]))
        hidden = s.vision(images)
        if kind == "vision":  # FP32 packet as profiled (upcast from bfloat16, lossless)
            out = {"h0": hidden[0].float(), "h1": hidden[1].float()} | side
        else:
            embs = s.connect(hidden)
            if kind == "prefix":  # FP32 packet as profiled (upcast from bfloat16, lossless)
                out = {"e0": embs[0].float(), "e1": embs[1].float()} | side
            elif kind == "prefix4":
                q = [torch.round((e.clamp(s.lo, s.hi) - s.lo) / s.scale) for e in embs]
                out = {"q0": pack4(q[0]), "q1": pack4(q[1]),
                       "shape": torch.tensor([*embs[0].shape, *embs[1].shape], dtype=torch.int64)} | side
            elif kind == "kv":
                embs_, pads, atts = s.prefix(embs, img_masks, tok, lmask, state)
                kv = s.kvfill(embs_, pads, atts)
                out = {"pads": pads}
                for layer, d in kv.items():
                    out[f"k{layer}"], out[f"v{layer}"] = d["key_states"], d["value_states"]
            else:
                raise ValueError(f"unknown SmolVLA option kind {kind!r}")
        blob = pack(out)  # includes the device -> CPU copy, as in the profile
        return blob, None, {"robot_ms": (time.perf_counter() - t0) * 1e3}

    @staticmethod
    def check(result: dict, body: bytes, label) -> int | None:
        return None  # no ground truth per frame


class EdgeSmolVLA:
    def __init__(self, model: Model, device: str = "cuda"):
        from lerobot.policies.smolvla.modeling_smolvla import pad_vector

        self.model = model
        self.s = _Stages(device)
        self.pad_vector = pad_vector

    def decode(self, o: Option, payload: bytes, uid: int) -> dict:
        """CPU part: bytes -> tensors (and nibbles -> levels for prefix4)."""
        x = unpack(payload)
        if o.spec["kind"] == "prefix4":
            shp = x.pop("shape").tolist()
            x["q0"], x["q1"] = unpack4(x["q0"], shp[:3]), unpack4(x["q1"], shp[3:])
        return x

    @torch.inference_mode()
    def serve(self, o: Option, x: dict, header: dict) -> tuple[dict, bytes]:
        s, kind, dev = self.s, o.spec["kind"], self.s.device
        x = {k: v.to(dev, non_blocking=True) for k, v in x.items()}
        if kind == "kv":
            pads = x.pop("pads")
            layers = sorted({int(k[1:]) for k in x})
            kv = {i: {"key_states": x[f"k{i}"], "value_states": x[f"v{i}"]} for i in layers}
        else:
            if kind == "raw":
                images, img_masks, tok, lmask, state = s.prep(s.batch(x["img"], x["state"], x["tok"]))
                embs = s.connect(s.vision(images))
            else:
                img_masks = [m.reshape(1) for m in x["imask"]]
                tok = x["tok"].long()[None]
                lmask = torch.ones_like(tok, dtype=torch.bool)
                state = self.pad_vector(x["state"][None].float(), s.flow.config.max_state_dim)
                dt = s.vlm.vision_model.dtype  # back to the model's bfloat16 (exact)
                if kind == "vision":
                    embs = s.connect([x["h0"].to(dt), x["h1"].to(dt)])
                elif kind == "prefix":
                    embs = [x["e0"].to(dt), x["e1"].to(dt)]
                elif kind == "prefix4":
                    embs = [s.lo + x[k].float() * s.scale for k in ("q0", "q1")]
                else:
                    raise ValueError(f"unknown SmolVLA option kind {kind!r}")
            embs_, pads, atts = s.prefix(embs, img_masks, tok, lmask, state)
            kv = s.kvfill(embs_, pads, atts)
        act = s.denoise(pads, kv, int(header["uid"]))[0].float().cpu()
        return {"action_shape": list(act.shape)}, act.numpy().tobytes()
