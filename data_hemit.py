# data_hemit.py - 适配HEMIT配对数据集
import os
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import numpy as np
from torch.utils.data import DataLoader

def make_tfms(image_size=256, train=True):
    """增强数据增强（HEMIT需要更强的泛化能力）"""
    if train:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            # 病理图像特有：90度旋转
            transforms.RandomApply([transforms.RandomRotation((90, 90))], p=0.5),
            # 轻微颜色抖动（模拟染色变异）
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
            transforms.ToTensor()
        ])
    else:
        return transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor()
        ])


class HEMITDataset(Dataset):
    """
    HEMIT配对数据集（H&E → mIHC）
    
    适配实际数据结构：
    root/
    ├── train/
    │   ├── input/  ← H&E图像
    │   │   └── [7941,48408]_patch_0_0.tif
    │   └── label/  ← mIHC图像（RGB合成：DAPI+CD3+panCK）
    │       └── [7941,48408]_patch_0_0.tif
    ├── val/
    │   ├── input/
    │   └── label/
    └── test/
        ├── input/
        └── label/
    """
    def __init__(self, root: str, image_size: int = 256, train: bool = True, 
                 split: str = 'train'):
        super().__init__()
        self.root = root
        self.image_size = image_size
        self.train = train
        self.split = split
        
        # 构建文件路径列表（适配input/label结构）
        input_dir = os.path.join(root, split, "input")
        label_dir = os.path.join(root, split, "label")
        
        # 检查目录是否存在
        if not os.path.exists(input_dir):
            raise FileNotFoundError(f"输入目录不存在: {input_dir}")
        if not os.path.exists(label_dir):
            raise FileNotFoundError(f"标签目录不存在: {label_dir}")
        
        # 获取所有input文件（支持.tif, .png, .jpg）
        input_files = sorted([f for f in os.listdir(input_dir) 
                             if f.endswith(('.tif', '.tiff', '.png', '.jpg', '.jpeg'))])
        
        # 构建配对列表
        self.pairs = []
        for fname in input_files:
            input_path = os.path.join(input_dir, fname)
            label_path = os.path.join(label_dir, fname)
            
            # 验证label文件存在（文件名必须完全一致）
            if os.path.exists(input_path) and os.path.exists(label_path):
                self.pairs.append({
                    'input': input_path,  # H&E
                    'label': label_path,  # mIHC
                    'filename': fname
                })
            else:
                print(f"⚠️  警告: 缺少配对label - {fname}")
        
        assert len(self.pairs) > 0, f"未找到配对数据！检查路径：{root}/{split}"
        print(f"✓ 加载{split}集: {len(self.pairs)}对配对图像 (input ↔ label)")
        
        # 数据增强
        self.tfm = make_tfms(image_size, train=train)
    
    def __len__(self):
        return len(self.pairs)
    
    def __getitem__(self, idx):
        pair = self.pairs[idx]
        
        # 加载input (H&E)
        input_img = Image.open(pair['input']).convert('RGB')
        
        # 加载label (mIHC RGB合成图)
        label_img = Image.open(pair['label']).convert('RGB')
        
        # 同步数据增强（关键！确保input和label做相同的变换）
        seed = torch.randint(0, 2**32, (1,)).item()
        
        torch.manual_seed(seed)
        input_tensor = self.tfm(input_img)
        
        torch.manual_seed(seed)  # 重置seed确保同步
        label_tensor = self.tfm(label_img)
        
        return {
            "he": input_tensor,      # [3, H, W] in [0, 1] - H&E输入
            "mihc": label_tensor,    # [3, H, W] in [0, 1] - mIHC标签
            "filename": pair['filename']
        }


def make_hemit_loaders(root: str, image_size=256, batch_size=8, num_workers=4):
    """
    创建HEMIT数据加载器（train/val/test）
    
    适配实际数据结构：
    root/
    ├── train/
    │   ├── input/  ← H&E
    │   └── label/  ← mIHC
    ├── val/
    │   ├── input/
    │   └── label/
    └── test/
        ├── input/
        └── label/
    
    Args:
        root: HEMIT数据集根目录 (例如: /data/lpc/virtual_staining/HEIHCDIT/data/HEMIT)
        image_size: 图像尺寸（默认256，HEMIT原始是1024可以resize）
        batch_size: 批量大小
        num_workers: 数据加载线程数
    
    Returns:
        train_loader, val_loader, test_loader
    """
    print(f"\n{'='*60}")
    print(f"加载HEMIT数据集: {root}")
    print(f"图像尺寸: {image_size}x{image_size}, Batch Size: {batch_size}")
    print(f"{'='*60}")
    
    train_ds = HEMITDataset(root, image_size, train=True, split='train')
    val_ds = HEMITDataset(root, image_size, train=False, split='val')
    test_ds = HEMITDataset(root, image_size, train=False, split='test')
    
    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True,
        num_workers=num_workers, pin_memory=True, drop_last=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    test_loader = DataLoader(
        test_ds, batch_size=batch_size, shuffle=False,
        num_workers=num_workers, pin_memory=True
    )
    
    print(f"✓ 训练集: {len(train_ds)} samples ({len(train_loader)} batches)")
    print(f"✓ 验证集: {len(val_ds)} samples ({len(val_loader)} batches)")
    print(f"✓ 测试集: {len(test_ds)} samples ({len(test_loader)} batches)")
    print(f"{'='*60}\n")
    
    return train_loader, val_loader, test_loader