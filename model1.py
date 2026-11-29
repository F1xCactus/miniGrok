
import math
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint


@dataclass
class ModelConfig:
    vocab_size: int = 32768
    max_seq_len: int = 2048
    d_model: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    num_experts: int = 8
    top_k: int = 2
    use_shared_expert: bool = True
    d_expert: int = 1024  
    nope_layer_interval: int = 4
    rope_theta: float = 500000.0
    norm_eps: float = 1e-6
    aux_loss_coef: float = 0.01
    dropout: float = 0.0

    @property
    def head_dim(self) -> int:
        assert self.d_model % self.n_heads == 0
        return self.d_model // self.n_heads

# %%
class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim), requires_grad=True)

    def norm(self, x: torch.Tensor) -> torch.Tensor:
        x_sqrd = x.pow(2)
        mean_sq = x_sqrd.mean(-1, keepdim=True)
        return x * torch.rsqrt(mean_sq + self.eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_float = x.float()
        x_norm = self.norm(x_float).type_as(x)
        return x_norm * self.weight.type_as(x)

# %%
def precompute_freqs_cis(
    dim: int, max_seq_len: int, theta: float = 500000.0
) -> tuple[torch.Tensor, torch.Tensor]:
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(0, max_seq_len)
    angles = torch.outer(t, freqs)
    emb = torch.cat([angles, angles], dim=-1)
    return torch.cos(emb), torch.sin(emb)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def apply_rotary_emb(
    xq: torch.Tensor,
    xk: torch.Tensor,
    freqs_cis: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    cos, sin = freqs_cis
    cos = cos.unsqueeze(0).unsqueeze(2)
    sin = sin.unsqueeze(0).unsqueeze(2)

    xq_out = (xq.float() * cos + rotate_half(xq.float()) * sin).type_as(xq)
    xk_out = (xk.float() * cos + rotate_half(xk.float()) * sin).type_as(xk)
    return xq_out, xk_out

# %%
class GroupedQueryAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.head_dim
        self.dropout = cfg.dropout

        self.q_dim = self.n_heads * self.head_dim
        self.kv_dim = self.n_kv_heads * self.head_dim

        self.wqkv = nn.Linear(cfg.d_model, self.q_dim + 2 * self.kv_dim, bias=False)
        self.wo = nn.Linear(self.q_dim, cfg.d_model, bias=False)

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        B, T, _ = x.shape

        qkv = self.wqkv(x)
        xq, xk, xv = qkv.split([self.q_dim, self.kv_dim, self.kv_dim], dim=-1) 
        
        xq = xq.view(B, T, self.n_heads, self.head_dim)
        xk = xk.view(B, T, self.n_kv_heads, self.head_dim)
        xv = xv.view(B, T, self.n_kv_heads, self.head_dim)

        if freqs_cis is not None:
            xq, xk = apply_rotary_emb(xq, xk, freqs_cis)

        xq = xq.transpose(1, 2)
        xk = xk.transpose(1, 2)
        xv = xv.transpose(1, 2)

        if kv_cache is not None:
            past_k, past_v = kv_cache
            xk = torch.cat([past_k, xk], dim=2)
            xv = torch.cat([past_v, xv], dim=2)
        new_kv_cache = (xk, xv)

        is_causal = (kv_cache is None) and (T > 1)
        attn_out = F.scaled_dot_product_attention(
            xq , xk, xv,
            dropout_p=self.dropout if self.training else 0.0,
            is_causal=is_causal,
            enable_gqa=(self.n_heads != self.n_kv_heads)
        )

        attn_out = attn_out.transpose(1, 2).contiguous().view(B, T, self.q_dim)
        return self.wo(attn_out), new_kv_cache

# %%
class SwiGLUExpert(nn.Module):
    def __init__(self, d_model: int, d_expert: int):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_expert, bias=False)
        self.w_up = nn.Linear(d_model, d_expert, bias=False)
        self.w_down = nn.Linear(d_expert, d_model, bias=False)
        self.silu = nn.SiLU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w_down(self.silu(self.w_gate(x)) * self.w_up(x))

# %%
class MoELayer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.num_experts = cfg.num_experts
        self.top_k = cfg.top_k
        self.use_shared_expert = cfg.use_shared_expert

        self.router = nn.Linear(cfg.d_model, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList(
            [SwiGLUExpert(cfg.d_model, cfg.d_expert) for _ in range(cfg.num_experts)]
        )

        if self.use_shared_expert:
            self.shared_expert = SwiGLUExpert(cfg.d_model, cfg.d_expert)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, T, D = x.shape
        x_flat = x.view(-1, D)  
        routed_out = torch.zeros_like(x_flat)

        logits = self.router(x_flat)
        probs = F.softmax(logits.float(), dim=-1)
        top_k_probs, top_k_indices = torch.topk(probs, k=self.top_k)
        top_k_probs = top_k_probs / top_k_probs.sum(dim=-1, keepdim=True)

        for i, expert in enumerate(self.experts):
            token_idx, k_idx = torch.where(top_k_indices == i)
            if token_idx.numel() == 0:
                continue
            x_selected = x_flat[token_idx]
            weights = top_k_probs[token_idx, k_idx].unsqueeze(-1)
            expert_out = expert(x_selected) * weights.type_as(x_flat)
            routed_out.index_add_(0, token_idx, expert_out)

        if self.use_shared_expert:
            routed_out = routed_out + self.shared_expert(x_flat)

        f = F.one_hot(top_k_indices, num_classes=self.num_experts).float().mean(dim=(0, 1))
        P = probs.mean(0)
        aux_loss = self.num_experts * torch.sum(f * P)
        return routed_out.view(B, T, D), aux_loss

# %%
class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig, layer_idx: int):
        super().__init__()
        self.attn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.attn = GroupedQueryAttention(cfg)
        self.ffn_norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.moe = MoELayer(cfg)
        self.use_rope = (layer_idx + 1) % 4 != 0

    def forward(
        self,
        x: torch.Tensor,
        freqs_cis: tuple[torch.Tensor, torch.Tensor] | None = None,
        kv_cache: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        rope_freqs = freqs_cis if self.use_rope else None
        attn_out, new_cache = self.attn(self.attn_norm(x), rope_freqs, kv_cache)
        h = x + attn_out
        moe_out, aux_loss = self.moe(self.ffn_norm(h))
        out = h + moe_out
        return out, aux_loss, new_cache


# %%


class Transformer(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.use_checkpoint = False
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.layers = nn.ModuleList(
            [TransformerBlock(cfg, layer_idx=i) for i in range(cfg.n_layers)]
        )
        self.norm = RMSNorm(cfg.d_model, eps=cfg.norm_eps)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.embed_tokens.weight

        cos, sin = precompute_freqs_cis(cfg.head_dim, cfg.max_seq_len, cfg.rope_theta)
        self.register_buffer("freqs_cos", cos, persistent=False)
        self.register_buffer("freqs_sin", sin, persistent=False)

        self.apply(self._init_weights)
        self._scale_residual_projections()

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def _scale_residual_projections(self) -> None:
        scale = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for layer in self.layers:
            torch.nn.init.normal_(layer.attn.wo.weight, mean=0.0, std=scale)
            for expert in layer.moe.experts:
                torch.nn.init.normal_(expert.w_down.weight, mean=0.0, std=scale)
            if layer.moe.use_shared_expert:
                torch.nn.init.normal_(layer.moe.shared_expert.w_down.weight, mean=0.0, std=scale)

    def forward(
        self,
        input_ids: torch.Tensor,
        kv_caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None,
        use_cache: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]] | None]:
        x = self.embed_tokens(input_ids)
        B, T = input_ids.shape
        total_aux_loss = torch.zeros((), device=x.device, dtype=torch.float32)
        start_pos = kv_caches[0][0].shape[2] if kv_caches is not None else 0
        freqs_cis = (
            self.freqs_cos[start_pos : start_pos + T],
            self.freqs_sin[start_pos : start_pos + T],
        )
        new_caches = [] if use_cache else None

        for i, layer in enumerate(self.layers):
            layer_cache = kv_caches[i] if kv_caches is not None else None
            if self.training and self.use_checkpoint and not use_cache:
                x, aux_loss, new_cache = checkpoint(
                    layer, x, freqs_cis, None, use_reentrant=False
                )
            else:
                x, aux_loss, new_cache = layer(x, freqs_cis=freqs_cis, kv_cache=layer_cache)

            total_aux_loss = total_aux_loss + aux_loss
            if use_cache:
                new_caches.append(new_cache)

        x = self.norm(x)
        logits = self.lm_head(x)
        return logits, total_aux_loss, new_caches


