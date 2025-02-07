import math
import torch
import torch.nn as nn

from einops import rearrange

from flash_attn.flash_attn_interface import l2attn_unpadded_qkvpacked_func, l2attn_unpadded_func
from flash_attn.bert_padding import unpad_input, pad_input


class L2Attention(nn.Module):
    """Implement the scaled dot product attention with softmax.
    Arguments
    ---------
        softmax_scale: The temperature to use for the softmax attention.
                      (default: 1/sqrt(d_keys) where d_keys is computed at
                      runtime)
        attention_dropout: The dropout rate to apply to the attention
                           (default: 0.1)
    """
    def __init__(self, softmax_scale=None, attention_dropout=0.0, device=None, dtype=None):
        super().__init__()
        self.softmax_scale = softmax_scale
        self.dropout_p = attention_dropout

    def forward(self, q, k, v, cross_attention=False, key_padding_mask=None, causal=False, cu_seqlens=None,
                max_s=None, need_weights=False):
        """Implements the multihead softmax attention.
        Arguments
        ---------
            qkv: The tensor containing the query, key, and value. (B, S, 3, H, D) if key_padding_mask is None
                if unpadded: (nnz, 3, h, d)
            key_padding_mask: a bool tensor of shape (B, S)
        """
        assert not need_weights
        assert q.dtype in [torch.float16, torch.bfloat16] \
                and k.dtype in [torch.float16, torch.bfloat16] \
                and v.dtype in [torch.float16, torch.bfloat16]
        assert q.is_cuda and k.is_cuda and v.is_cuda

        if cu_seqlens is None:
            batch_size = q.shape[0]
            seqlen_q = q.shape[1]
            seqlen_k = k.shape[1]
            if key_padding_mask is None:
                if cross_attention:
                    q = rearrange(q, 'b s ... -> (b s) ...')
                    k = rearrange(k, 'b s ... -> (b s) ...')
                    v = rearrange(v, 'b s ... -> (b s) ...')
                    max_s_q = seqlen_q
                    max_s_k = seqlen_k
                    cu_seqlens_q = torch.arange(0, (batch_size + 1) * seqlen_q, step=seqlen_q, 
                                                dtype=torch.int32, device=q.device)
                    cu_seqlens_k = torch.arange(0, (batch_size + 1) * seqlen_k, step=seqlen_k, 
                                                dtype=torch.int32, device=k.device)
                    output = l2attn_unpadded_func(
                        q, k, v, cu_seqlens_q, cu_seqlens_k, max_s_q, max_s_k,
                        self.dropout_p if self.training else 0.0,
                        softmax_scale=self.softmax_scale, causal=causal
                    )
                else:
                    assert seqlen_q == seqlen_k
                    qkv = torch.stack([q,k,v], dim=2)
                    seqlen = qkv.shape[1]
                    max_s = seqlen
                    qkv = rearrange(qkv, 'b s ... -> (b s) ...')
                    cu_seqlens = torch.arange(0, (batch_size + 1) * seqlen, step=seqlen,
                                                dtype=torch.int32, device=q.device)
                    output = l2attn_unpadded_qkvpacked_func(
                        qkv, cu_seqlens, max_s, self.dropout_p if self.training else 0.0,
                        softmax_scale=self.softmax_scale, causal=causal
                    )
                output = rearrange(output, '(b s) ... -> b s ...', b=batch_size)
            else:
                nheads = qkv.shape[-2]
                if cross_attention:
                    q = rearrange(q, 'b s h d -> b s (h d)')
                    k = rearrange(k, 'b s h d -> b s (h d)')
                    v = rearrange(v, 'b s h d -> b s (h d)')
                    q_unpad, indices_q, cu_seqlens_q, max_s_q = unpad_input(q, key_padding_mask)
                    k_unpad, indices_k, cu_seqlens_k, max_s_k = unpad_input(k, key_padding_mask)
                    v_unpad, _, _, _ = unpad_input(v, key_padding_mask)
                    q_unpad = rearrange(q_unpad, 'nnz (h d) -> nnz h d', h=nheads)
                    k_unpad = rearrange(k_unpad, 'nnz (h d) -> nnz h d', h=nheads)
                    v_unpad = rearrange(v_unpad, 'nnz (h d) -> nnz h d', h=nheads)
                    output_unpad = l2attn_unpadded_func(
                        q_unpad, k_unpad, v_unpad, cu_seqlens_q, cu_seqlens_k, max_s_q, max_s_k,
                        self.dropout_p if self.training else 0.0,
                        softmax_scale=self.softmax_scale, causal=causal
                    )
                    output = rearrange(pad_input(rearrange(output_unpad, 'nnz h d -> nnz (h d)'),
                                                indices_q, batch_size, seqlen_q),
                                    'b s (h d) -> b s h d', h=nheads)
                else:
                    assert seqlen_q == seqlen_k
                    qkv = torch.stack([q,k,v], dim=2)
                    seqlen = qkv.shape[1]
                    x = rearrange(qkv, 'b s three h d -> b s (three h d)')
                    x_unpad, indices, cu_seqlens, max_s = unpad_input(x, key_padding_mask)
                    x_unpad = rearrange(x_unpad, 'nnz (three h d) -> nnz three h d', three=3, h=nheads)
                    output_unpad = l2attn_unpadded_qkvpacked_func(
                        x_unpad, cu_seqlens, max_s, self.dropout_p if self.training else 0.0,
                        softmax_scale=self.softmax_scale, causal=causal
                    )
                    output = rearrange(pad_input(rearrange(output_unpad, 'nnz h d -> nnz (h d)'),
                                                indices, batch_size, seqlen),
                                    'b s (h d) -> b s h d', h=nheads)
        else:
            assert max_s is not None
            assert not cross_attention
            output = l2attn_unpadded_qkvpacked_func(
                qkv, cu_seqlens, max_s, self.dropout_p if self.training else 0.0,
                softmax_scale=self.softmax_scale, causal=causal
            )
        return output, None


class L2MHA(nn.Module):

    def __init__(self, embed_dim, num_heads, bias=True, batch_first=True, attention_dropout=0.0,
                 causal=False, device=None, dtype=None, **kwargs) -> None:
        assert batch_first
        factory_kwargs = {'device': device, 'dtype': dtype}
        super().__init__()
        self.embed_dim = embed_dim
        self.causal = causal

        self.num_heads = num_heads
        assert self.embed_dim % num_heads == 0, "self.kdim must be divisible by num_heads"
        self.head_dim = self.embed_dim // num_heads
        assert self.head_dim % 8 == 0 and self.head_dim <= 128, "Only support head_dim <= 128 and divisible by 8"

        self.Wqkv = nn.Linear(embed_dim, 3 * embed_dim, bias=bias, **factory_kwargs)
        self.inner_attn = L2Attention(attention_dropout=attention_dropout, **factory_kwargs)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias, **factory_kwargs)

    def forward(self, x, cross_attention=False, key_padding_mask=None, need_weights=False):
        """x: (batch, seqlen, hidden_dim) (where hidden_dim = num heads * head dim)
        key_padding_mask: bool tensor of shape (batch, seqlen)
        """
        qkv = self.Wqkv(x)
        qkv = rearrange(qkv, 'b s (three h d) -> b s three h d', three=3, h=self.num_heads)
        context, attn_weights = self.inner_attn(qkv[:,:,0,:,:], qkv[:,:,1,:,:], qkv[:,:,2,:,:], cross_attention=cross_attention,
                                            key_padding_mask=key_padding_mask, need_weights=need_weights, causal=self.causal)
        return self.out_proj(rearrange(context, 'b s h d -> b s (h d)')), attn_weights

