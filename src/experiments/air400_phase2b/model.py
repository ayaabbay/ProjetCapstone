"""Compression spatiale fixe puis petit CNN temporel non causal."""
import random

import numpy as np
import torch
from torch import nn


def seed_everything(seed=2026, threads=2):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)


def compress_video(video):
    """[B,3,T,32,32] RGB [0,1] → [B,96,T], sans cible ni identifiant.

    Moyennes RGB de grille 4×4, centrage temporel par fenêtre et RMS avec
    plancher 0.01 ; concaténation des différences premières (première à zéro).
    Aucun paramètre n'est appris sur la validation ou le test.
    """
    if video.ndim != 5 or video.shape[1] != 3 or video.shape[-2:] != (32, 32):
        raise ValueError("Vidéo attendue [B,3,T,32,32]")
    b, c, t, h, w = video.shape
    grid = video.reshape(b,c,t,4,8,4,8).mean(dim=(4,6))
    return compress_grid(grid)


def compress_grid(grid):
    """Grille RGB [B,3,T,4,4] moyenne native en flottants, non apprise."""
    if grid.ndim != 5 or grid.shape[1] != 3 or grid.shape[-2:] != (4,4):
        raise ValueError("Grille attendue [B,3,T,4,4]")
    b,_,t,_,_ = grid.shape
    pooled = grid.permute(0,1,3,4,2).reshape(b,48,t)
    centered = pooled-pooled.mean(dim=-1, keepdim=True)
    scale = centered.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(.01)
    z = centered/scale
    diff = torch.cat((torch.zeros_like(z[..., :1]), z[..., 1:]-z[..., :-1]), dim=-1)
    return torch.cat((z, diff), dim=1)


class TemporalBaseline(nn.Module):
    """19 105 paramètres, champ réceptif de 29 images, pas de poids téléchargés."""
    def __init__(self, mean=0., std=1., channels=32):
        super().__init__()
        self.project = nn.Sequential(nn.Conv1d(96, channels, 1), nn.GELU())
        self.blocks = nn.ModuleList([nn.Sequential(nn.Conv1d(channels, channels, 5, padding=2*d, dilation=d), nn.GELU()) for d in (1, 2, 4)])
        self.head = nn.Sequential(nn.Conv1d(channels, 16, 1), nn.GELU(), nn.Conv1d(16, 1, 1))
        self.register_buffer("target_mean", torch.tensor(float(mean)))
        self.register_buffer("target_std", torch.tensor(float(std)))

    def forward(self, features):
        if features.ndim != 3 or features.shape[1] != 96:
            raise ValueError("Représentation attendue [B,96,T]")
        x = self.project(features)
        for block in self.blocks:
            x = (x+block(x)) / (2.**.5)
        return self.target_mean + self.target_std*self.head(x).squeeze(1)

    def from_video(self, video):
        return self(compress_video(video))
