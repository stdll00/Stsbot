"""Frozen representation of public observations using the pinned pi3c10 features."""

import json

import numpy as np
import torch
from torch.nn import functional as F

from .characters import DEFAULT, PROFILES
from .teacher import network_module


def encoder(root, character=DEFAULT):
    """Import only the feature extractor, without pretrained decision or value weights."""
    module = network_module(root)
    path = root / PROFILES[character].teacher_dir()
    config = json.loads((path / "agent.json").read_text())
    with np.load(path / "agent.npz", allow_pickle=False) as z:
        features = {k: z[k] for k in z.files if k.startswith(("encoder.", "featurizer.", "trunk."))}

    # Net's constructor requires a policy and a critic, even for feature extraction.
    # Give it empty placeholders and discard them before exposing the encoder.
    config["model"].update(stacks="one", w_tower=0, policy_heads="shared")
    for key in ("w_pi.weight", "v.0.weight", "v.2.weight", "v.0.bias", "v.2.bias"):
        features[key] = np.empty((0, 0), dtype=np.float32)
    net = module.Net(config, features)
    del net.w_pi, net.v1, net.v2
    return net


class Block:
    """Run shared attention on CPU using PyTorch's fused kernels."""

    def __init__(self, block, eps):
        self.eps = eps
        self.ln1 = tuple(map(torch.from_numpy, block["ln1"]))
        self.ln2 = tuple(map(torch.from_numpy, block["ln2"]))
        self.bias = torch.from_numpy(np.stack([block[k] for k in ("same", "src", "sib")], -1))
        for name in ("qkv", "proj", "fc1", "fc2"):
            layer = block[name]
            setattr(self, name, (torch.from_numpy(layer.b), torch.from_numpy(layer.wt)))

    def __call__(self, x, relations):
        length, width = x.shape
        heads = self.bias.shape[0]
        bias = (self.bias @ relations).reshape(1, heads, length, length)
        norm = F.layer_norm(x, (width,), *self.ln1, self.eps)
        qkv = torch.addmm(self.qkv[0], norm, self.qkv[1]).reshape(length, 3, heads, -1)
        q, k, v = qkv.permute(1, 2, 0, 3).unsqueeze(1)
        attention = F.scaled_dot_product_attention(q, k, v, attn_mask=bias)
        merged = attention[0].transpose(0, 1).reshape(length, width)
        x = x + torch.addmm(self.proj[0], merged, self.proj[1])
        norm = F.layer_norm(x, (width,), *self.ln2, self.eps)
        hidden = F.gelu(torch.addmm(self.fc1[0], norm, self.fc1[1]))
        return x + torch.addmm(self.fc2[0], hidden, self.fc2[1])


class Backbone:
    def __init__(self, root, character=DEFAULT):
        self.net = encoder(root, character)
        self.blocks = [Block(b, self.net.eps) for b in self.net.blocks]
        self.norm = tuple(map(torch.from_numpy, self.net.ln))

    @torch.inference_mode()
    def __call__(self, obs):
        tokens, fractions = self.net.encode(obs, obs["mask"])
        x = torch.from_numpy(self.net._embed(tokens, fractions))
        relations = torch.from_numpy(np.stack(self.net._relations(tokens))).flatten(1)
        for block in self.blocks:
            x = block(x, relations)
        action_tokens = np.flatnonzero(tokens.action >= 0)
        rows = np.r_[tokens.types.index("GLOBAL"), action_tokens]
        features = F.layer_norm(x, (x.size(1),), *self.norm, self.net.eps).numpy()[rows]
        return tokens.action[action_tokens], features[0], features[1:]
