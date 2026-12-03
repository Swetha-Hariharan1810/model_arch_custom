import torch
from torch import Tensor, nn
import torch.nn.functional as F
import math
from typing import Optional, Dict
from flash_attn import flash_attn_varlen_func, flash_attn_func
from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa


def _get_unpad_data(padding_mask):
    seqlens_in_batch = padding_mask.sum(dim=-1, dtype=torch.int32)
    indices = torch.nonzero(padding_mask.flatten(), as_tuple=False).flatten()
    max_seqlen_in_batch = seqlens_in_batch.max().item()
    cu_seqlens = F.pad(
        torch.cumsum(seqlens_in_batch, dim=0, dtype=torch.torch.int32), (1, 0)
    )
    return (
        indices,
        cu_seqlens,
        max_seqlen_in_batch,
    )


class FlashAttention(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        kdim=None,
        vdim=None,
        dropout=0.0,
        self_attention=True,
        encoder_decoder_attention=False,
        bias=True,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.kdim = kdim if kdim is not None else embed_dim
        self.vdim = vdim if vdim is not None else embed_dim
        self.num_heads = num_heads
        assert embed_dim % num_heads == 0, "embed_dim must be divisible by num_heads"
        self.head_dim = embed_dim // num_heads
        self.self_attention = self_attention
        self.encoder_decoder_attention = encoder_decoder_attention
        assert self_attention ^ encoder_decoder_attention

        self.dropout = dropout

        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.k_proj = nn.Linear(self.kdim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(self.vdim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.reset_parameter()

    def reset_parameter(self):
        # Empirically observed the convergence to be much better with
        # the scaled initialization
        nn.init.xavier_uniform_(self.k_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.v_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.q_proj.weight, gain=1 / math.sqrt(2))
        nn.init.xavier_uniform_(self.out_proj.weight)
        if self.out_proj.bias is not None:
            nn.init.constant_(self.out_proj.bias, 0.0)

    def _unpad_input(self, query, key, value, key_padding_mask, query_length):
        indices_k, cu_seqlens_k, max_seqlen_in_batch_k = _get_unpad_data(
            key_padding_mask
        )
        batch_size, kv_seq_len, num_key_value_heads, head_dim = key.shape
        assert num_key_value_heads == self.num_heads
        assert head_dim == self.head_dim
        key_layer = index_first_axis(
            key.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim),
            indices_k,
        )
        value_layer = index_first_axis(
            value.reshape(batch_size * kv_seq_len, num_key_value_heads, head_dim),
            indices_k,
        )
        if self.self_attention:
            query_layer = index_first_axis(
                query.reshape(batch_size * kv_seq_len, self.num_heads, head_dim),
                indices_k,
            )
            cu_seqlens_q = cu_seqlens_k
            max_seqlen_in_batch_q = max_seqlen_in_batch_k
            indices_q = indices_k
        else:
            query_layer = query.reshape(
                batch_size * query_length, self.num_heads, head_dim
            )
            cu_seqlens_q = torch.arange(
                0,
                batch_size * query_length + 1,
                query_length,
                dtype=torch.int32,
                device=query.device,
            )
            max_seqlen_in_batch_q = query_length
            indices_q = torch.arange(
                0, batch_size * query_length, dtype=torch.int64, device=query.device
            )
        return (
            query_layer,
            key_layer,
            value_layer,
            indices_q,
            (cu_seqlens_q, cu_seqlens_k),
            (max_seqlen_in_batch_q, max_seqlen_in_batch_k),
        )

    def _get_input_buffer(
        self, incremental_state: Optional[Dict[str, Dict[str, Optional[Tensor]]]]
    ) -> Dict[str, Optional[Tensor]]:
        # we haven't support incremental state yet in flash attention
        empty_result: Dict[str, Optional[Tensor]] = {}
        return empty_result

    def forward(
        self,
        query: Tensor,
        key: Optional[Tensor] = None,
        value: Optional[Tensor] = None,
        key_padding_mask: Optional[Tensor] = None,
        incremental_state: Optional[
            Dict[str, Dict[str, Optional[Tensor]]]
        ] = None,  # will support in future
        need_weights: bool = False,  # not supported yet
        attn_mask: Optional[Tensor] = None,
        static_kv: bool = False,  # not used in flash attention
        need_head_weights: bool = False,  # not supported yet
    ):
        assert incremental_state is None, "incremental_state not supported yet"
        q_len, bsz, _ = query.size()
        kv_seq_len, _, _ = key.size()
        q = (
            self.q_proj(query)
            .transpose(0, 1)
            .view(bsz, q_len, self.num_heads, self.head_dim)
        )
        if key is None:
            k = self.k_proj(query)
        else:
            k = self.k_proj(key)
        k = k.transpose(0, 1).view(bsz, kv_seq_len, self.num_heads, self.head_dim)
        if value is None:
            v = self.v_proj(query)
        else:
            v = self.v_proj(value)
        v = v.transpose(0, 1).view(bsz, kv_seq_len, self.num_heads, self.head_dim)

        if key_padding_mask is not None:
            key_padding_mask = key_padding_mask.eq(0)
            (
                q,
                k,
                v,
                indices_q,
                cu_seq_lens,
                max_seq_lens,
            ) = self._unpad_input(q, k, v, key_padding_mask, q_len)

            cu_seqlens_q, cu_seqlens_k = cu_seq_lens
            max_seqlen_in_batch_q, max_seqlen_in_batch_k = max_seq_lens
            attn_output_unpad = flash_attn_varlen_func(
                q,
                k,
                v,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                max_seqlen_q=max_seqlen_in_batch_q,
                max_seqlen_k=max_seqlen_in_batch_k,
                dropout_p=self.dropout,
                softmax_scale=None,  # default to 1/sqrt(d)
                causal=attn_mask is not None,
            )
            attn_output = pad_input(attn_output_unpad, indices_q, bsz, q_len)
        else:
            attn_output = flash_attn_func(
                q,
                k,
                v,
                self.dropout,
                softmax_scale=None,
                causal=attn_mask is not None,
            )
        attn_output = attn_output.transpose(0, 1).contiguous().view(q_len, bsz, -1)
        attn_output = self.out_proj(attn_output)
        return attn_output, None
