import torch
import torch.nn as nn
import torch.nn.functional as F

class ContextualSliceTransformer(nn.Module):
    def __init__(self, num_slices=3, hidden_dim=96, transformer_layers=2, num_heads=4, out_channels=32):
        super().__init__()
        self.num_slices = num_slices
        self.token_embed = nn.Sequential(
            nn.Linear(4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 2,
            batch_first=True,
            activation="gelu",
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.slice_weights = nn.Linear(hidden_dim, 1)
        self.context_conv = nn.Sequential(
            nn.Conv2d(num_slices + 2, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, track_running_stats=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, track_running_stats=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        b, c, h, w = x.shape
        assert c == self.num_slices, f"Expected {self.num_slices} slices, got {c}"
        slice_mean = x.mean(dim=(2, 3))
        slice_std = x.view(b, c, -1).std(dim=-1)
        diff = torch.zeros(b, c, device=x.device)
        if c > 1:
            diffs = (x[:, 1:] - x[:, :-1]).abs().mean(dim=(2, 3))
            diff[:, 1:] = diffs
            diff[:, 0] = diffs[:, 0]
        descriptors = torch.stack(
            [slice_mean, slice_std + 1e-6, diff, slice_mean * slice_std], dim=-1
        )
        tokens = self.token_embed(descriptors)
        tokens = self.transformer(tokens)
        weights = torch.softmax(self.slice_weights(tokens).squeeze(-1), dim=1)
        fused = torch.sum(x * weights.view(b, c, 1, 1), dim=1, keepdim=True)
        diff_map = torch.zeros(b, 1, h, w, device=x.device)
        if c > 1:
            diff_map = (x[:, 1:] - x[:, :-1]).abs().mean(dim=1, keepdim=True)
        context = torch.cat([x, fused, diff_map], dim=1)
        features = self.context_conv(context)
        diff_energy = diff / (diff.sum(dim=1, keepdim=True) + 1e-6)
        return features, weights, diff_energy


class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, track_running_stats=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels, track_running_stats=True),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.pool = nn.MaxPool2d(2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x):
        return self.conv(self.pool(x))


class Up(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.up = nn.ConvTranspose2d(in_channels, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diff_x // 2, diff_x - diff_x // 2,
                        diff_y // 2, diff_y - diff_y // 2])
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class CSTUNet(nn.Module):
    def __init__(self, num_slices=3, base_channels=32,
                 hidden_dim=96, transformer_layers=2, num_heads=4):
        super().__init__()
        self.slice_encoder = ContextualSliceTransformer(
            num_slices=num_slices,
            hidden_dim=hidden_dim,
            transformer_layers=transformer_layers,
            num_heads=num_heads,
            out_channels=base_channels,
        )
        self.inc = DoubleConv(base_channels, base_channels)
        self.down1 = Down(base_channels, base_channels * 2)
        self.down2 = Down(base_channels * 2, base_channels * 4)
        self.down3 = Down(base_channels * 4, base_channels * 8)
        self.up1 = Up(base_channels * 8, base_channels * 4)
        self.up2 = Up(base_channels * 4, base_channels * 2)
        self.up3 = Up(base_channels * 2, base_channels)
        self.out_conv = nn.Conv2d(base_channels, 1, kernel_size=1)

    def forward(self, x):
        fused, weights, diff_energy = self.slice_encoder(x)
        x1 = self.inc(fused)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x = self.up1(x4, x3)
        x = self.up2(x, x2)
        x = self.up3(x, x1)
        logits = self.out_conv(x)
        return logits, weights, diff_energy