import torch
import torch.nn as nn

class RangeNorm(nn.Module):
    def forward(self, x):
        b = x.size(0)
        x_flat = x.view(b, -1)
        mins = x_flat.min(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
        maxs = x_flat.max(dim=1, keepdim=True)[0].view(b, 1, 1, 1)
        return (x - mins) / (maxs - mins + 1e-8)

class SimpleDCDR(nn.Module):
    def __init__(self, scale=2):
        super().__init__()
        self.norm = RangeNorm()
        self.deg_encoder = nn.Sequential(
            nn.Conv2d(1, 8, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1)
        )
        self.path_a = nn.Sequential(
            nn.AvgPool2d(2),
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(16, 16, kernel_size=2, stride=2)
        )
        self.path_b = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, kernel_size=3, padding=1)
        )
        self.cond_proj = nn.Conv2d(8, 32, kernel_size=1)
        self.fusion = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size=1),
            nn.ReLU()
        )
        self.upsample = nn.Sequential(
            nn.Conv2d(16, 16 * (scale ** 2), kernel_size=3, padding=1),
            nn.PixelShuffle(scale),
            nn.Conv2d(16, 1, kernel_size=3, padding=1)
        )

    def forward(self, x):
        x_norm = self.norm(x)
        cond = self.cond_proj(self.deg_encoder(x_norm))
        out_a = self.path_a(x_norm)
        out_b = self.path_b(x_norm)
        combined = torch.cat([out_a, out_b], dim=1)
        conditioned = combined * torch.sigmoid(cond)
        out = self.fusion(conditioned)
        return self.upsample(out)
