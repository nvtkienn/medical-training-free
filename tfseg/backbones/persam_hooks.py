"""PerSAM's two decoder modifications, re-applied to any SAM-family TwoWayTransformer
(SAM1 / SAM2 / SAM3 share this decoder) by temporarily overriding instance `forward`s.

Reproduces third_party/Personalize-SAM/per_segment_anything/modeling/transformer.py:
  * Target-guided attention: in every TwoWayAttentionBlock, the token->image cross attention is
        attn = softmax(q k^T / sqrt(d));  attn = softmax(attn + attn_sim)
    (NOT in the final token->image attention).
  * Target-semantic prompting: `queries += target_embedding` before each block, and
    `q += target_embedding` before the final attention.
Equivalence with the original code is checked in tests/test_persam_hooks.py.
"""
from __future__ import annotations

import math
import types
from contextlib import contextmanager

import torch


def _guided_attention_forward(attn_sim):
    def forward(self, q, k, v, *args, **kwargs):
        q, k, v = self.q_proj(q), self.k_proj(k), self.v_proj(v)
        q = self._separate_heads(q, self.num_heads)
        k = self._separate_heads(k, self.num_heads)
        v = self._separate_heads(v, self.num_heads)
        c = q.shape[-1]
        attn = (q @ k.permute(0, 1, 3, 2)) / math.sqrt(c)
        attn = torch.softmax(attn, dim=-1)
        attn = torch.softmax(attn + attn_sim.to(attn.dtype), dim=-1)
        out = self._recombine_heads(attn @ v)
        return self.out_proj(out)
    return forward


def _semantic_transformer_forward(target_embedding):
    def forward(self, image_embedding, image_pe, point_embedding, *args, **kwargs):
        bs, c, h, w = image_embedding.shape
        image_embedding = image_embedding.flatten(2).permute(0, 2, 1)
        image_pe = image_pe.flatten(2).permute(0, 2, 1)
        te = target_embedding.to(point_embedding.dtype)
        # In the original, `queries = point_embedding; queries += te` is IN-PLACE on the first
        # iteration, so the query positional embedding also carries te for all later uses.
        point_embedding = point_embedding + te
        queries, keys = point_embedding, image_embedding
        for i, layer in enumerate(self.layers):
            if i > 0:
                queries = queries + te
            queries, keys = layer(queries=queries, keys=keys, query_pe=point_embedding, key_pe=image_pe)
        q = queries + point_embedding + te
        k = keys + image_pe
        attn_out = self.final_attn_token_to_image(q=q, k=k, v=keys)
        queries = self.norm_final_attn(queries + attn_out)
        return queries, keys
    return forward


@contextmanager
def persam_guidance(transformer, attn_sim=None, target_embedding=None):
    """attn_sim: (1,1,1,h*w) on the decoder's image-embedding grid; target_embedding: (1,1,C)."""
    patched = []
    try:
        if attn_sim is not None:
            for layer in transformer.layers:
                m = layer.cross_attn_token_to_image
                m.forward = types.MethodType(_guided_attention_forward(attn_sim), m)
                patched.append(m)
        if target_embedding is not None:
            transformer.forward = types.MethodType(_semantic_transformer_forward(target_embedding),
                                                   transformer)
            patched.append(transformer)
        yield
    finally:
        for m in patched:
            del m.forward            # back to the class method
