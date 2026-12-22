"""Model-specific CPU inference for the locally installed Ministral 3 14B Q4_K_M."""

from .inspect_model import p, base, tensors, data
from pathlib import Path
import ctypes as ct
import numpy as np
import torch
import torch.nn.functional as F
import math

from tokenizers import Tokenizer, models, decoders, pre_tokenizers
import json

torch.set_num_threads(4)
tokens = data["tokenizer.ggml.tokens"]
tokenizer = Tokenizer(
    models.BPE(
        dict(zip(tokens, range(len(tokens)))),
        [tuple(s.split(" ")) for s in data["tokenizer.ggml.merges"]],
    )
)
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tokenizer.decoder = decoders.ByteLevel()


def enc(s):
    ids = tokenizer.encode(s).ids
    assert tokenizer.decode(ids) == s
    return ids


def encode_messages(messages, tools):
    """Single user turn. Use the GGUF control markers, with no injected assistant persona."""
    ids = [1]  # BOS
    for msg in messages:
        role = msg["role"]
        if role == "user":
            if tools:
                ids.extend(
                    [
                        5,
                        *enc(
                            json.dumps(tools, ensure_ascii=False, separators=(",", ":"))
                        ),
                        6,
                    ]
                )
            ids.extend([3, *enc(msg["content"]), 4])
        elif role == "system":
            ids.extend([17, *enc(msg["content"]), 18])
        elif role == "assistant":
            for tool in msg["tool_calls"]:
                ids.extend(
                    [
                        9,
                        *enc(tool["function"]["name"]),
                        32,
                        *enc(tool["function"]["arguments"]),
                        2,
                    ]
                )
        elif role == "tool":
            ids.extend([7, *enc(msg["content"]), 8])
    return ids


# A private mapping keeps the GGUF unchanged. Unpack only a slab of rows at a time.
memory = np.memmap(p, mode="c", dtype=np.uint8)
matrix = ct.CDLL(str(Path(__file__).with_name("unpack.dylib"))).matrix
matrix.argtypes = [
    ct.c_void_p,
    ct.c_int,
    ct.c_int,
    ct.c_int,
    ct.c_void_p,
    ct.c_int,
    ct.c_void_p,
    ct.c_void_p,
]
matrix.restype = None


def weight(k, x=None, ids=None):
    shape, kind, offset = tensors[k + ".weight"]
    if kind == 0:
        return torch.from_numpy(
            np.frombuffer(memory, np.float32, count=shape[0], offset=base + offset)
        )
    assert kind in (12, 14) and shape[1] % 256 == 0
    if ids is not None:
        if not ids or not all(type(i) is int and 0 <= i < shape[0] for i in ids):
            raise ValueError("Bad token id")
        indices = np.asarray(ids, dtype=np.int32)
        y = torch.empty(len(ids), shape[1])
        matrix(
            memory.ctypes.data + base + offset,
            kind,
            len(ids),
            shape[1],
            None,
            0,
            y.data_ptr(),
            indices.ctypes.data,
        )
    else:
        if (
            x.ndim != 2
            or x.shape[1] != shape[1]
            or x.dtype != torch.float32
            or x.device.type != "cpu"
        ):
            raise ValueError("Bad activation shape or type")
        x = x.contiguous()
        y = torch.empty(len(x), shape[0])
        matrix(
            memory.ctypes.data + base + offset,
            kind,
            shape[0],
            shape[1],
            x.data_ptr(),
            len(x),
            y.data_ptr(),
            None,
        )
    return y


def norm(x, k):
    return F.rms_norm(x, (5120,), weight(k), eps=1e-5)


# Rotary frequencies and YaRN interpolation for the installed model.
freq = 1 / (1e9 ** (torch.arange(64) / 64))


def cutoff(n):
    return 64 * math.log(16384 / (n * 2 * math.pi)) / math.log(1e9)


lo, hi = math.floor(cutoff(32)), math.ceil(cutoff(1))
ramp = ((torch.arange(64) - lo) / (hi - lo)).clamp(0, 1)
freq *= 1 - ramp + ramp / 16


@torch.inference_mode()
def step(ids, cache):
    offset = cache[0][0].shape[1] if cache else 0
    angle = freq[None, None, :] * torch.arange(offset, offset + len(ids))[:, None, None]
    c, s = angle.cos(), angle.sin()

    def rotate(x):
        a, b = x[..., ::2], x[..., 1::2]
        return torch.stack((a * c - b * s, a * s + b * c), dim=-1).flatten(-2)

    x = weight("token_embd", ids=ids)
    for i in range(40):
        key = "blk.%d." % i
        h = norm(x, key + "attn_norm")
        q, k, v = [weight(key + "attn_" + n, h).view(len(x), -1, 128) for n in "qkv"]
        q, k, v = (
            rotate(q).transpose(0, 1),
            rotate(k).transpose(0, 1),
            v.transpose(0, 1),
        )
        if offset:
            assert len(ids) == 1
            prev = cache[i]
            k = torch.cat([prev[0], k], dim=1)
            v = torch.cat([prev[1], v], dim=1)
        cache[i] = (k, v)
        z = F.scaled_dot_product_attention(
            q[None],
            k.repeat_interleave(4, 0)[None],
            v.repeat_interleave(4, 0)[None],
            is_causal=not offset,
        )
        x = x + weight(key + "attn_output", z[0].transpose(0, 1).reshape(len(x), 4096))
        h = norm(x, key + "ffn_norm")
        x = x + weight(
            key + "ffn_down",
            F.silu(weight(key + "ffn_gate", h)) * weight(key + "ffn_up", h),
        )
    logits = weight("output", norm(x[-1:], "output_norm"))[0]
    if not torch.isfinite(logits).all():
        raise ValueError("invalid logits")
    return int(logits.argmax())


def generate(ids):
    print("input", len(ids), flush=True)
    cache = {}
    generated = []

    for _ in range(70):
        token = step(ids if not generated else generated[-1:], cache)

        if token == 2:
            return generated
        generated.append(token)
    raise RuntimeError("length limit")
