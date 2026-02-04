import torch
import torch.nn as nn
import segmentation_models_pytorch as smp

class SwinUNET(nn.Module):
    def __init__(self, encoder_name="tu-swin_tiny_patch4_window7_224", encoder_weights="imagenet",
                 in_channels=3, classes=1):
        super().__init__()

        self.model = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
            decoder_use_batchnorm=True,
            decoder_channels=(256, 128, 64, 32, 16),
            decoder_attention_type=None,
        )

    def forward(self, x):
        return self.model(x)

def create_swin_unet(encoder_name="tu-swin_tiny_patch4_window7_224", encoder_weights="imagenet",
                     in_channels=3, classes=1, **kwargs):
    return SwinUNET(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes
    )
