import math

import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return (x * self.weight.float()).to(dtype)


def build_rope_cache(seq_len, head_dim, device, base=10000.0):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    pos = torch.arange(seq_len, device=device).float()
    freqs = torch.outer(pos, inv_freq)
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos(), emb.sin()


def rotate_half(x):
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rope(x, cos, sin):
    cos = cos[None, None, : x.shape[-2], :]
    sin = sin[None, None, : x.shape[-2], :]
    return x * cos + rotate_half(x) * sin


class Attention(nn.Module):
    def __init__(self, d_model, n_heads, dropout):
        super().__init__()
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)
        self.dropout = dropout

    def forward(self, x, cos, sin, attn_mask):
        b, t, _ = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        y = F.scaled_dot_product_attention(
            q, k, v, attn_mask=attn_mask,
            dropout_p=self.dropout if self.training else 0.0)
        y = y.transpose(1, 2).reshape(b, t, -1)
        return self.out(y)


class FeedForward(nn.Module):
    def __init__(self, d_model, hidden, dropout):
        super().__init__()
        self.gate = nn.Linear(d_model, hidden, bias=False)
        self.up = nn.Linear(d_model, hidden, bias=False)
        self.down = nn.Linear(hidden, d_model, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return self.down(self.drop(F.gelu(self.gate(x)) * self.up(x)))


class Block(nn.Module):
    def __init__(self, d_model, n_heads, ffn_hidden, dropout):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = Attention(d_model, n_heads, dropout)
        self.norm2 = RMSNorm(d_model)
        self.ffn = FeedForward(d_model, ffn_hidden, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, cos, sin, attn_mask):
        x = x + self.drop(self.attn(self.norm1(x), cos, sin, attn_mask))
        x = x + self.ffn(self.norm2(x))
        return x


class Tagger(nn.Module):
    def __init__(self, vocab_size=16000, n_tags=1535, d_model=256, embed_dim=128,
                 n_layers=4, n_heads=4, ffn_hidden=1024, max_seq_len=64,
                 dropout=0.1):
        super().__init__()
        self.max_seq_len = max_seq_len
        self.head_dim = d_model // n_heads
        self.embed = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.embed_proj = nn.Linear(embed_dim, d_model, bias=False)
        self.blocks = nn.ModuleList(
            Block(d_model, n_heads, ffn_hidden, dropout) for _ in range(n_layers))
        self.norm = RMSNorm(d_model)
        self.detect_head = nn.Linear(d_model, 2)
        self.correct_head = nn.Linear(d_model, n_tags)
        self.drop = nn.Dropout(dropout)

        cos, sin = build_rope_cache(max_seq_len, d_model // n_heads, torch.device("cpu"))
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

        self.apply(self._init)

    @staticmethod
    def _init(module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, std=0.02)
            if module.padding_idx is not None:
                with torch.no_grad():
                    module.weight[module.padding_idx].zero_()

    def _rope(self, seq_len, device, dtype):
        if seq_len > self.rope_cos.shape[0]:
            cos, sin = build_rope_cache(seq_len, self.head_dim, device)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)
        return (self.rope_cos[:seq_len].to(device=device, dtype=dtype),
                self.rope_sin[:seq_len].to(device=device, dtype=dtype))

    def forward(self, input_ids, attention_mask):
        x = self.drop(self.embed_proj(self.embed(input_ids)))
        cos, sin = self._rope(x.shape[1], x.device, x.dtype)
        mask = attention_mask[:, None, None, :].bool()
        for block in self.blocks:
            x = block(x, cos, sin, mask)
        x = self.norm(x)
        return self.detect_head(x), self.correct_head(x)

    def n_params(self):
        return sum(p.numel() for p in self.parameters())

    def param_report(self):
        groups = {"embedding": 0, "encoder": 0, "detect_head": 0, "correct_head": 0}
        for name, p in self.named_parameters():
            if name.startswith(("embed.", "embed_proj.")):
                groups["embedding"] += p.numel()
            elif name.startswith("detect_head"):
                groups["detect_head"] += p.numel()
            elif name.startswith("correct_head"):
                groups["correct_head"] += p.numel()
            else:
                groups["encoder"] += p.numel()
        return groups
