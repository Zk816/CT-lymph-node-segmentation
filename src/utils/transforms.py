import albumentations as A
from albumentations.pytorch import ToTensorV2


def get_train_transforms(config):
    aug = config["augmentation"]
    image_size = aug["image_size"]
    return A.Compose([
        A.Resize(image_size, image_size),
        A.ShiftScaleRotate(
            shift_limit=aug.get("shift_limit", 0.05),
            scale_limit=aug.get("scale_limit", 0.05),
            rotate_limit=aug.get("rotation_limit", 10),
            p=aug.get("shift_scale_prob", 0.5),
        ),
        A.ElasticTransform(
            alpha=aug.get("elastic_alpha", 8),
            sigma=aug.get("elastic_sigma", 4),
            p=aug.get("elastic_prob", 0.3),
        ),
        A.RandomBrightnessContrast(
            brightness_limit=aug.get("brightness_limit", 0.1),
            contrast_limit=aug.get("contrast_limit", 0.1),
            p=aug.get("intensity_prob", 0.3),
        ),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])


def get_val_transforms(config):
    image_size = config["augmentation"]["image_size"]
    return A.Compose([
        A.Resize(image_size, image_size),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2(),
    ])
