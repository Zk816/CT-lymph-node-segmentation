"""
TransUNet: Transformers Make Strong Encoders for Medical Image Segmentation
Official architecture based on: https://arxiv.org/abs/2102.04306

Uses official components:
- ResNet50 encoder from torchvision (official PyTorch implementation)
- Vision Transformer from timm (official implementation)
- Hybrid architecture following the original paper
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
import timm


class Conv2dReLU(nn.Sequential):
    """Standard conv block with BN and ReLU"""
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


class DecoderBlock(nn.Module):
    """TransUNet decoder block with skip connections"""
    def __init__(self, in_channels, skip_channels, out_channels, use_skip=True):
        super().__init__()
        self.use_skip = use_skip
        if use_skip:
            self.conv1 = Conv2dReLU(in_channels + skip_channels, out_channels)
        else:
            self.conv1 = Conv2dReLU(in_channels, out_channels)
        self.conv2 = Conv2dReLU(out_channels, out_channels)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None and self.use_skip:
            # Ensure sizes match before concatenation
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class TransUNet(nn.Module):
    """
    TransUNet with official architecture components:
    - ResNet50 encoder (official torchvision)
    - Vision Transformer (official timm)
    - Hybrid CNN-Transformer architecture

    Args:
        img_size: Input image size (default: 224 for ViT compatibility)
        in_channels: Number of input channels (default: 3)
        num_classes: Number of output classes (default: 1)
        vit_name: ViT model name from timm (default: 'vit_base_patch16_224')
        pretrained_resnet: Use ImageNet pretrained ResNet50 (default: True)
        pretrained_vit: Use pretrained ViT (default: True)
    """
    def __init__(
        self,
        img_size=224,
        in_channels=3,
        num_classes=1,
        vit_name='vit_base_patch16_224',
        pretrained_resnet=True,
        pretrained_vit=True,
        decoder_channels=(256, 128, 64, 16),
    ):
        super().__init__()

        self.img_size = img_size
        self.num_classes = num_classes

        # ============================================
        # CNN Encoder: Official ResNet50 from torchvision
        # ============================================
        if pretrained_resnet:
            resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1)
        else:
            resnet = resnet50(weights=None)

        # Modify first conv if input channels != 3
        if in_channels != 3:
            self.input_conv = nn.Conv2d(in_channels, 3, kernel_size=1)
            self.need_input_proj = True
        else:
            self.need_input_proj = False

        # Extract ResNet layers (first 3 blocks as in official TransUNet)
        self.encoder0 = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu
        )  # Output: 64 channels, H/2, W/2

        self.encoder1 = nn.Sequential(
            resnet.maxpool,
            resnet.layer1
        )  # Output: 256 channels, H/4, W/4

        self.encoder2 = resnet.layer2  # Output: 512 channels, H/8, W/8
        self.encoder3 = resnet.layer3  # Output: 1024 channels, H/16, W/16

        # ============================================
        # Transformer: Official ViT from timm
        # ============================================
        # ViT always uses 3 channels (either original or projected input)
        self.vit = timm.create_model(
            vit_name,
            pretrained=pretrained_vit,
            img_size=img_size,
            in_chans=3,  # ViT always uses 3 channels
            num_classes=0,
            global_pool='',
        )

        vit_features = self.vit.embed_dim  # 768 for ViT-Base
        patch_size = self.vit.patch_embed.patch_size[0]  # 16 for patch16
        self.n_patches = (img_size // patch_size) ** 2

        # ============================================
        # Hybrid Connection: Project ViT output to CNN feature space
        # ============================================
        self.vit_to_cnn = nn.Sequential(
            nn.Conv2d(vit_features, 1024, kernel_size=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )

        # ============================================
        # Decoder: Cascaded Upsampler (CUP)
        # ============================================
        # decoder_channels: [256, 128, 64, 16]
        # First decoder doesn't use skip (processes bottleneck features)
        self.decoder4 = DecoderBlock(1024, 0, decoder_channels[0], use_skip=False)  # 1024 -> 256
        self.decoder3 = DecoderBlock(decoder_channels[0], 512, decoder_channels[1])  # 256 + 512 -> 128
        self.decoder2 = DecoderBlock(decoder_channels[1], 256, decoder_channels[2])  # 128 + 256 -> 64
        self.decoder1 = DecoderBlock(decoder_channels[2], 64, decoder_channels[3])   # 64 + 64 -> 16

        # Final segmentation head
        self.segmentation_head = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            Conv2dReLU(decoder_channels[3], decoder_channels[3]),
            nn.Conv2d(decoder_channels[3], num_classes, kernel_size=1)
        )

    def forward(self, x):
        B, C, H, W = x.shape

        # Input projection if needed (both CNN and ViT use projected input)
        if self.need_input_proj:
            x_input = self.input_conv(x)
        else:
            x_input = x

        # ============================================
        # CNN Encoder Path (skip connections)
        # ============================================
        skip0 = self.encoder0(x_input)  # 64, H/2, W/2
        skip1 = self.encoder1(skip0)  # 256, H/4, W/4
        skip2 = self.encoder2(skip1)  # 512, H/8, W/8
        skip3 = self.encoder3(skip2)  # 1024, H/16, W/16

        # ============================================
        # Vision Transformer Path (uses same input as CNN)
        # ============================================
        x_vit = self.vit.forward_features(x_input)  # (B, N+1, D) or (B, N, D)

        # Remove CLS token if present
        if x_vit.shape[1] == self.n_patches + 1:
            x_vit = x_vit[:, 1:]  # Remove CLS token

        # Reshape to 2D feature map
        B, N, D = x_vit.shape
        h = w = int(N ** 0.5)
        x_vit = x_vit.transpose(1, 2).reshape(B, D, h, w)  # (B, D, h, w)

        # Upsample ViT output to match CNN feature map size (H/16, W/16)
        if x_vit.shape[2:] != skip3.shape[2:]:
            x_vit = F.interpolate(x_vit, size=skip3.shape[2:], mode='bilinear', align_corners=False)

        # Project ViT features to CNN feature dimension
        x_vit = self.vit_to_cnn(x_vit)  # (B, 1024, H/16, W/16)

        # ============================================
        # Fusion: Add CNN and ViT features
        # ============================================
        x = skip3 + x_vit  # Element-wise addition (hybrid features)

        # ============================================
        # Decoder Path with skip connections
        # ============================================
        x = self.decoder4(x, None)     # 1024 -> 256, H/8
        x = self.decoder3(x, skip2)    # 256 + 512 -> 128, H/4
        x = self.decoder2(x, skip1)    # 128 + 256 -> 64, H/2
        x = self.decoder1(x, skip0)    # 64 + 64 -> 16, H

        # Final segmentation
        logits = self.segmentation_head(x)  # H, W

        return logits


def create_transunet(
    img_size=224,
    in_channels=3,
    num_classes=1,
    vit_name='vit_base_patch16_224',
    pretrained_resnet=True,
    pretrained_vit=True,
    decoder_channels=(256, 128, 64, 16),
):
    """
    Create TransUNet model with official architecture components

    Args:
        img_size: Input image size (224 recommended for ViT-Base-Patch16)
        in_channels: Number of input channels
        num_classes: Number of output classes
        vit_name: ViT model from timm ('vit_base_patch16_224', 'vit_large_patch16_224')
        pretrained_resnet: Use ImageNet pretrained ResNet50
        pretrained_vit: Use pretrained ViT
        decoder_channels: Decoder channel configuration

    Returns:
        TransUNet model
    """
    return TransUNet(
        img_size=img_size,
        in_channels=in_channels,
        num_classes=num_classes,
        vit_name=vit_name,
        pretrained_resnet=pretrained_resnet,
        pretrained_vit=pretrained_vit,
        decoder_channels=decoder_channels,
    )
