import segmentation_models_pytorch as smp

def create_unetplusplus(encoder_name="resnet34", encoder_weights="imagenet", in_channels=3, classes=1):
    return smp.UnetPlusPlus(
        encoder_name=encoder_name,
        encoder_weights=encoder_weights,
        in_channels=in_channels,
        classes=classes,
    )
