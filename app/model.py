"""A small decoder-only transformer and image encoder, initialized from scratch."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import gguf
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .config import PRESETS

VOCAB_SIZE = 259
UNK = 256
BOS = 257
EOS = 258
IMAGE_SIZE = 32
IMAGE_TOKENS = 16


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.weight


def rope(x: torch.Tensor) -> torch.Tensor:
    """Interleaved rotary pairs, matching the GGUF/Llama.cpp NORM convention."""
    length, head_dim = x.shape[2], x.shape[3]
    inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2, device=x.device, dtype=torch.float32) / head_dim))
    angles = torch.outer(torch.arange(length, device=x.device, dtype=torch.float32), inv_freq)
    cos = angles.cos().to(x.dtype)[None, None, :, :]
    sin = angles.sin().to(x.dtype)[None, None, :, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    return torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1).flatten(-2)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, ffn: int):
        super().__init__()
        self.heads = heads
        self.head_dim = dim // heads
        self.attn_norm = RMSNorm(dim)
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.ffn_norm = RMSNorm(dim)
        self.gate = nn.Linear(dim, ffn, bias=False)
        self.up = nn.Linear(dim, ffn, bias=False)
        self.down = nn.Linear(ffn, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.attn_norm(x)
        q = rope(self.q(h).view(b, t, self.heads, self.head_dim).transpose(1, 2))
        k = rope(self.k(h).view(b, t, self.heads, self.head_dim).transpose(1, 2))
        v = self.v(h).view(b, t, self.heads, self.head_dim).transpose(1, 2)
        attention = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attention = attention.transpose(1, 2).contiguous().view(b, t, d)
        x = x + self.attn_out(attention)
        h = self.ffn_norm(x)
        return x + self.down(F.silu(self.gate(h)) * self.up(h))


class VisionEncoder(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.conv = nn.Conv2d(3, dim, kernel_size=8, stride=8)
        self.projection = nn.Linear(dim, dim)
        self.norm = RMSNorm(dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        x = self.conv(images).flatten(2).transpose(1, 2)
        return self.norm(self.projection(F.gelu(x)))


class ForgeModel(nn.Module):
    def __init__(self, preset: str = "tiny", context: int = 128):
        super().__init__()
        self.preset = preset
        self.context = context
        p = PRESETS[preset]
        self.dim = p["dim"]
        self.heads = p["heads"]
        self.layers_count = p["layers"]
        self.ffn = p["ffn"]
        self.embedding = nn.Embedding(VOCAB_SIZE, self.dim)
        self.blocks = nn.ModuleList([Block(self.dim, self.heads, self.ffn) for _ in range(self.layers_count)])
        self.norm = RMSNorm(self.dim)
        self.lm_head = nn.Linear(self.dim, VOCAB_SIZE, bias=False)
        self.vision = VisionEncoder(self.dim)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, nn.Embedding, nn.Conv2d)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if isinstance(module, (nn.Linear, nn.Conv2d)) and module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, ids: torch.Tensor, images: torch.Tensor | None = None) -> torch.Tensor:
        x = self.embedding(ids)
        if images is not None:
            x = torch.cat((self.vision(images), x), dim=1)
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.norm(x))

    @torch.inference_mode()
    def generate(self, prompt: str, max_tokens: int = 100, temperature: float = 0.8, top_k: int = 40) -> str:
        self.eval()
        device = next(self.parameters()).device
        ids = [BOS] + list(prompt.encode("utf-8"))
        if not prompt:
            ids = [BOS]
        generated: list[int] = []
        for _ in range(max_tokens):
            window = ids[-(self.context - 1):]
            logits = self(torch.tensor([window], device=device))[0, -1, :].float()
            logits[UNK] = -float("inf")
            logits[BOS] = -float("inf")
            if temperature <= 0:
                next_id = int(torch.argmax(logits).item())
            else:
                logits = logits / temperature
                if top_k and top_k < VOCAB_SIZE:
                    values, _ = torch.topk(logits, top_k)
                    logits[logits < values[-1]] = -float("inf")
                next_id = int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())
            if next_id == EOS:
                break
            generated.append(next_id)
            ids.append(next_id)
        return bytes(generated).decode("utf-8", errors="replace")


def byte_token_strings() -> list[str]:
    """The standard GPT-2 reversible byte alphabet; no pretrained tokenizer is used."""
    direct = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    mapped = {byte: chr(byte) for byte in direct}
    extra = 256
    for byte in range(256):
        if byte not in mapped:
            mapped[byte] = chr(extra)
            extra += 1
    return [mapped[byte] for byte in range(256)] + ["<unk>", "<s>", "</s>"]


def export_gguf(model: ForgeModel, path: Path, config: dict[str, Any], name: str, step: int) -> None:
    """Export the trained text decoder as an F32 Llama GGUF with a byte tokenizer."""
    writer = gguf.GGUFWriter(path, arch="llama")
    writer.add_name(name)
    writer.add_description("A text decoder trained from random weights with Forge. The optional image encoder is not part of this text-only GGUF.")
    writer.add_context_length(config["context"])
    writer.add_embedding_length(model.dim)
    writer.add_block_count(model.layers_count)
    writer.add_feed_forward_length(model.ffn)
    writer.add_head_count(model.heads)
    writer.add_head_count_kv(model.heads)
    writer.add_layer_norm_rms_eps(1e-5)
    writer.add_rope_dimension_count(model.dim // model.heads)
    writer.add_rope_freq_base(10000.0)
    writer.add_vocab_size(VOCAB_SIZE)
    writer.add_file_type(gguf.LlamaFileType.ALL_F32)
    writer.add_uint32("forge.training_step", step)
    writer.add_string("forge.model_preset", model.preset)
    writer.add_tokenizer_model("gpt2")
    writer.add_tokenizer_pre("gpt-2")
    writer.add_token_list(byte_token_strings())
    writer.add_token_scores([0.0] * VOCAB_SIZE)
    writer.add_token_types([gguf.TokenType.NORMAL] * 256 + [gguf.TokenType.UNKNOWN, gguf.TokenType.CONTROL, gguf.TokenType.CONTROL])
    # gguf-py cannot encode an empty array. This inert pair never occurs: special
    # tokens are parsed separately, and no merge can form either from raw bytes.
    writer.add_token_merges(["<s> </s>"])
    writer.add_unk_token_id(UNK)
    writer.add_bos_token_id(BOS)
    writer.add_eos_token_id(EOS)
    writer.add_pad_token_id(EOS)
    writer.add_add_bos_token(True)
    writer.add_add_eos_token(False)
    writer.add_add_space_prefix(False)
    writer.add_bool("tokenizer.ggml.clean_spaces", False)
    # A completion-style chat template is optional; it does not claim instruction tuning.
    writer.add_chat_template("{% for message in messages %}{{ message['role'] | capitalize }}: {{ message['content'] }}\n{% endfor %}{% if add_generation_prompt %}Assistant:{% endif %}")

    state = model.state_dict()
    tensors = {
        "token_embd.weight": state["embedding.weight"],
        "output_norm.weight": state["norm.weight"],
        "output.weight": state["lm_head.weight"],
    }
    for i in range(model.layers_count):
        for target, source in {
            "attn_norm": "attn_norm", "attn_q": "q", "attn_k": "k", "attn_v": "v", "attn_output": "attn_out",
            "ffn_norm": "ffn_norm", "ffn_gate": "gate", "ffn_up": "up", "ffn_down": "down",
        }.items():
            tensors[f"blk.{i}.{target}.weight"] = state[f"blocks.{i}.{source}.weight"]
    for name, tensor in tensors.items():
        writer.add_tensor(name, tensor.detach().cpu().float().numpy().copy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
