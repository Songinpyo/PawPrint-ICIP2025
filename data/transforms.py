from torchvision import transforms

def get_train_transforms(config):
    """Get training data transforms
        random_horizontal_flip: 0.5
        random_rotation: 15
        color_jitter:
        brightness: 0.2
        contrast: 0.2
        saturation: 0.2
        hue: 0.1
        gaussian_blur: 0.5
    """
    return transforms.Compose([
        transforms.Resize((config['data']['image_size'], config['data']['image_size'])),
        transforms.RandomHorizontalFlip(p=config['augmentation']['random_horizontal_flip']),
        transforms.RandomRotation(config['augmentation']['random_rotation']),
        transforms.ColorJitter(
            brightness=config['augmentation']['color_jitter']['brightness'],
            contrast=config['augmentation']['color_jitter']['contrast'],
            saturation=config['augmentation']['color_jitter']['saturation'],
            hue=config['augmentation']['color_jitter']['hue']
        ),
        transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 2.0)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])

def get_val_transforms(config):
    """Get validation/test data transforms"""
    return transforms.Compose([
        transforms.Resize((config['data']['image_size'], config['data']['image_size'])),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ]) 