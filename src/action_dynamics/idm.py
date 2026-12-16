"""Inverse dynamics from projected endpoint embeddings."""

import torch
from torch import nn


def make_head(embedding_dim, action_block_dim, blocks=1):
    return nn.Sequential(
        nn.Linear(2 * embedding_dim, 256),
        nn.ReLU(),
        nn.Linear(256, 256),
        nn.ReLU(),
        nn.Linear(256, blocks * action_block_dim),
    )


def inverse_loss(head, embeddings, actions, blocks=1):
    if blocks == 1:
        adjacent = torch.cat([embeddings[:, :-1], embeddings[:, 1:]], dim=-1)
        return (head(adjacent) - actions[:, :-1]).pow(2).mean()
    count = embeddings.shape[1] - blocks
    if count < 1:
        raise ValueError("Three-step inverse dynamics needs at least four frames.")
    endpoints = torch.cat([embeddings[:, :count], embeddings[:, blocks:]], dim=-1)
    target = torch.cat([actions[:, index:index + count] for index in range(blocks)], dim=-1)
    return (head(endpoints) - target).pow(2).mean()
