# TransUNet baseline: hybrid ResNet50 + ViT encoder with a CUP decoder (arXiv:2102.04306).

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet50, ResNet50_Weights
import timm


# Conv + BN + ReLU block.
class Conv2dReLU(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__(
            nn.Conv2d(in_channels, out_channels, kernel_size, padding=padding, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )


# Upsample, optional skip concat, two conv blocks.
class DecoderBlock(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, use_skip=True):
        super().__init__()
        self.use_skip = use_skip
        self.conv1 = Conv2dReLU(in_channels + skip_channels if use_skip else in_channels, out_channels)
        self.conv2 = Conv2dReLU(out_channels, out_channels)
        self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False)

    def forward(self, x, skip=None):
        x = self.up(x)
        if skip is not None and self.use_skip:
            if x.shape[2:] != skip.shape[2:]:
                x = F.interpolate(x, size=skip.shape[2:], mode='bilinear', align_corners=False)
            x = torch.cat([x, skip], dim=1)
        return self.conv2(self.conv1(x))


# ResNet50 + ViT features fused, decoded back to a segmentation map.
class TransUNet(nn.Module):

    def __init__(self, img_size=224, in_channels=3, num_classes=1,
                 vit_name='vit_base_patch16_224', pretrained_resnet=True,
                 pretrained_vit=True, decoder_channels=(256, 128, 64, 16)):
        super().__init__()
        self.img_size = img_size

        resnet = resnet50(weights=ResNet50_Weights.IMAGENET1K_V1 if pretrained_resnet else None)

                                                                                            
        if in_channels != 3:
            self.input_conv = nn.Conv2d(in_channels, 3, kernel_size=1)
            self.need_input_proj = True
        else:
            self.need_input_proj = False

        self.encoder0 = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu)
        self.encoder1 = nn.Sequential(resnet.maxpool, resnet.layer1)
        self.encoder2 = resnet.layer2
        self.encoder3 = resnet.layer3

        self.vit = timm.create_model(
            vit_name, pretrained=pretrained_vit, img_size=img_size,
            in_chans=3, num_classes=0, global_pool='',
        )
        vit_features = self.vit.embed_dim
        patch_size = self.vit.patch_embed.patch_size[0]
        self.n_patches = (img_size // patch_size) ** 2

                                                                                 
        self.vit_to_cnn = nn.Sequential(
            nn.Conv2d(vit_features, 1024, kernel_size=1),
            nn.BatchNorm2d(1024),
            nn.ReLU(inplace=True)
        )

        dc = decoder_channels
        self.decoder4 = DecoderBlock(1024,  0,    dc[0], use_skip=False)
        self.decoder3 = DecoderBlock(dc[0], 512,  dc[1])
        self.decoder2 = DecoderBlock(dc[1], 256,  dc[2])
        self.decoder1 = DecoderBlock(dc[2], 64,   dc[3])
        self.segmentation_head = nn.Sequential(
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=False),
            Conv2dReLU(dc[3], dc[3]),
            nn.Conv2d(dc[3], num_classes, kernel_size=1)
        )

    def forward(self, x):
        x_input = self.input_conv(x) if self.need_input_proj else x

        skip0 = self.encoder0(x_input)
        skip1 = self.encoder1(skip0)
        skip2 = self.encoder2(skip1)
        skip3 = self.encoder3(skip2)

        x_vit = self.vit.forward_features(x_input)
        if x_vit.shape[1] == self.n_patches + 1:
            x_vit = x_vit[:, 1:]                   
        B, N, D = x_vit.shape
        h = w = int(N ** 0.5)
        x_vit = x_vit.transpose(1, 2).reshape(B, D, h, w)
        if x_vit.shape[2:] != skip3.shape[2:]:
            x_vit = F.interpolate(x_vit, size=skip3.shape[2:], mode='bilinear', align_corners=False)

        x = skip3 + self.vit_to_cnn(x_vit)

        x = self.decoder4(x, None)
        x = self.decoder3(x, skip2)
        x = self.decoder2(x, skip1)
        x = self.decoder1(x, skip0)
        return self.segmentation_head(x)


# Factory for TransUNet.
def create_transunet(img_size=224, in_channels=3, num_classes=1,
                     vit_name='vit_base_patch16_224', pretrained_resnet=True,
                     pretrained_vit=True, decoder_channels=(256, 128, 64, 16)):
    return TransUNet(img_size=img_size, in_channels=in_channels, num_classes=num_classes,
                     vit_name=vit_name, pretrained_resnet=pretrained_resnet,
                     pretrained_vit=pretrained_vit, decoder_channels=decoder_channels)
