"""Alternative training objectives and action conditioning."""

from torch import nn
from torch.nn import functional as F

from .lewm.module import ARPredictor


class ActionFiLM(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.affine = nn.Linear(width, 2 * width)
        nn.init.xavier_uniform_(self.affine.weight, gain=0.1)
        nn.init.zeros_(self.affine.bias)

    def forward(self, x, action):
        scale, shift = self.affine(action).chunk(2, dim=-1)
        return x * (1 + scale) + shift


class FiLMPredictor(ARPredictor):
    def __init__(self, *, hidden_dim, depth, **kwargs):
        super().__init__(hidden_dim=hidden_dim, depth=depth, **kwargs)
        self.film = nn.ModuleList(ActionFiLM(hidden_dim) for _ in range(depth))

    def forward(self, x, c):
        stack = self.transformer
        x = stack.input_proj(self.dropout(x + self.pos_embedding[:, :x.shape[1]]))
        c = stack.cond_proj(c)
        for condition, block in zip(self.film, stack.layers, strict=True):
            x = block(condition(x, c), c)
        return stack.output_proj(stack.norm(x))


def pixel_decoder(embedding_dim):
    return nn.Sequential(
        nn.Linear(embedding_dim, 128 * 7 * 7), nn.Unflatten(1, (128, 7, 7)),
        nn.ConvTranspose2d(128, 96, 4, stride=2, padding=1), nn.GELU(),
        nn.ConvTranspose2d(96, 48, 4, stride=2, padding=1), nn.GELU(),
        nn.ConvTranspose2d(48, 3, 4, stride=2, padding=1), nn.Sigmoid(),
    )


def reconstruction_target(pixels):
    import torch

    with torch.no_grad():
        target = pixels.flatten(0, 1).float()
        if pixels.dtype == torch.uint8:
            target = target / 255
        else:
            mean = target.new_tensor((0.485, 0.456, 0.406))[None, :, None, None]
            std = target.new_tensor((0.229, 0.224, 0.225))[None, :, None, None]
            target = target * std + mean
        return F.interpolate(target, size=(56, 56), mode="area").clamp_(0, 1)
