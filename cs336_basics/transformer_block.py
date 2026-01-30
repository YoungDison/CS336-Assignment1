import torch.nn as nn
import torch
import numpy as np
from einops import rearrange, einsum
from cs336_basics import basics


class RMSNorm(nn.Module):
    def __init__(self, d_model: int, eps: float = 1e-5, device=None, dtype=None):
        super().__init__()
        device = device if device else torch.device('cpu')
        dtype = dtype if dtype else torch.float32
        self.eps = eps
        self.weights = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))

    def forward(self,x: torch.Tensor) -> torch.Tensor:
        x_type = x.dtype
        x = x.to(torch.float32)
        x_norm = torch.sqrt(self.eps + torch.mean(x * x, dim=-1, keepdim=True))
        x = x / x_norm * self.weights
        return x.to(x_type) 
    
class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff):
        super().__init__()
        sigma = np.sqrt(2 / (d_model + d_ff))
        # self.w1 = nn.Parameter(nn.init.trunc_normal_(torch.empty(d_ff, d_model), std=sigma, a=-3*sigma, b=3*sigma))
        # self.w2 = nn.Parameter(nn.init.trunc_normal_(torch.empty(d_model, d_ff), std=sigma, a=-3*sigma, b=3*sigma))
        # self.w3 = nn.Parameter(nn.init.trunc_normal_(torch.empty(d_ff, d_model), std=sigma, a=-3*sigma, b=3*sigma))
        self.w1 = basics.Linear(d_model, d_ff)
        self.w2 = basics.Linear(d_ff, d_model)
        self.w3 = basics.Linear(d_model, d_ff)
    def forward(self, in_features):
        w1x = self.w1(in_features)
        w3x = self.w3(in_features)
        return self.w2(w1x * torch.sigmoid(w1x) * w3x)
    
class RotaryPositionEmbedding(nn.Module):
    def __init__(self, theta: float, d_k: int, max_seq_len: int, device=None):
        super().__init__()
        assert d_k % 2 == 0
        idx = torch.arange(0, max_seq_len, device=device).view(max_seq_len, 1)
        numerator = theta ** (torch.arange(0, d_k, 2, device=device)/d_k)
        numerator.unsqueeze_(0)
        theta_mat = idx / numerator
        sin, cos = torch.sin(theta_mat), torch.cos(theta_mat)
        self.register_buffer("sin_cached", sin, persistent=False)
        self.register_buffer("cos_cached", cos, persistent=False)
    def forward(self, x: torch.Tensor, token_positions: torch.Tensor) -> torch.Tensor:
        # x:[..., seq_len, d_k], token_positions: [..., seq_len]
        assert x.shape[-2] == token_positions.shape[-1]
        needed_sin = self.sin_cached[token_positions]
        needed_cos = self.cos_cached[token_positions]
        x_rearrange = rearrange(x, "... (half_k k) -> k ... half_k", k=2)
        x_odd = x_rearrange[0]
        x_even = x_rearrange[1]
        x_odd_sin, x_odd_cos = x_odd * needed_sin, x_odd * needed_cos
        x_even_sin, x_even_cos = x_even * needed_sin, x_even * needed_cos
        final_odd = x_odd_cos - x_even_sin
        final_even = x_odd_sin + x_even_cos
        final = torch.concatenate((final_odd.unsqueeze_(-1), final_even.unsqueeze_(-1)), dim=-1)
        final_re = rearrange(final, "... half last2 -> ... (half last2)")
        return final_re

def softmax(x: torch.Tensor, dim: int):
    x_max = torch.max(x, dim=dim, keepdim=True).values
    x_stab = x - x_max
    x_exp = torch.exp(x_stab)
    return x_exp / torch.sum(x_exp, dim=dim, keepdim=True)

def scaled_dot_product_attention(q: torch.Tensor, k, v, mask: list[list[bool]]):
    # mask: [query, key]
    dot_product = einsum(q, k, "batch ... query d_k, batch ... key d_k -> batch ... query key")
    scaled_factor = np.sqrt(q.shape[-1])
    coff = dot_product / scaled_factor
    mask_coff = torch.where(mask, coff, -torch.inf)
    softmax_coff = softmax(mask_coff, dim=-1)
    return einsum(softmax_coff, v, "batch ... query key, batch ... key d_v -> batch ... query d_v")

class multihead_self_attention(nn.Module):
    def __init__(self, d_model, num_heads):
        super().__init__()
        assert d_model % num_heads == 0
        self.num_heads = num_heads
        self.wq = basics.Linear(d_model, d_model)
        self.wk = basics.Linear(d_model, d_model)
        self.wv = basics.Linear(d_model, d_model)
        self.wo = basics.Linear(d_model, d_model)

    def forward(self, x, rope_tuple=None):
        Q, K, V = self.wq(x), self.wk(x), self.wv(x)
        Q = rearrange(Q, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        K = rearrange(K, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        V = rearrange(V, "... seq_len (num_heads d_k) -> ... num_heads seq_len d_k", num_heads=self.num_heads)
        seq_len = x.shape[-2]
        mask = torch.tril(torch.ones(seq_len, seq_len)) == 1
        if rope_tuple:
            rope, token_position = rope_tuple
            Q, K = rope(Q, token_position), rope(K, token_position)
        result = scaled_dot_product_attention(Q, K, V, mask)
        concat_result = rearrange(result, "... heads seq_len d_k -> ... seq_len (heads d_k)")
        return self.wo(concat_result)
    
class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff):
        super().__init__()
        self.RMSNorm1 = RMSNorm(d_model)
        self.mha = multihead_self_attention(d_model, num_heads)
        self.RMSNorm2 = RMSNorm(d_model)
        self.swiglu = SwiGLU(d_model, d_ff)

    def forward(self, x, rope_tuple=None):
        x_ = self.RMSNorm1(x) 
        x_ = self.mha(x_, rope_tuple)
        y = x + x_
        y_ = self.RMSNorm2(y)
        y_ = self.swiglu(y_)
        return y + y_

class transformer_lm(nn.Module):
    def __init__(self, vocab_size, d_model, num_layers, num_heads, rope_theta, context_length, d_ff):
        super().__init__()
        self.token_embeddings = basics.Embedding(vocab_size, d_model)
        self.layers = nn.ModuleList([TransformerBlock(d_model, num_heads, d_ff) for i in range(num_layers)])
        self.RMSNorm_final = RMSNorm(d_model)
        self.lm_head = basics.Linear(d_model, vocab_size)
        self.rope = RotaryPositionEmbedding(rope_theta, d_model/num_heads, context_length)
        # self.context_length = context_length
    
    def forward(self, x, token_position=None):
        x = self.token_embeddings(x)
        if not token_position:
            token_position = torch.arange(x.shape[-2])
        for layer in self.layers:
            x = layer(x, (self.rope, token_position))
        x = self.RMSNorm_final(x)
        return self.lm_head(x)
    
