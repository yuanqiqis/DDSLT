#!/usr/bin/env python3
# test_dataloader.py - 验证HEMIT数据集加载是否正确

import torch
import matplotlib.pyplot as plt
import numpy as np
from data_hemit import make_hemit_loaders

def visualize_batch(batch, title="数据样本"):
    """可视化一个batch的数据"""
    he = batch['he']      # [B, 3, H, W]
    mihc = batch['mihc']  # [B, 3, H, W]
    filenames = batch['filename']
    
    # 取前4个样本
    n_samples = min(4, he.size(0))
    
    fig, axes = plt.subplots(n_samples, 2, figsize=(10, 5*n_samples))
    if n_samples == 1:
        axes = axes[np.newaxis, :]
    
    for i in range(n_samples):
        # H&E (input)
        he_img = he[i].permute(1, 2, 0).numpy()  # [H, W, 3]
        axes[i, 0].imshow(he_img)
        axes[i, 0].set_title(f"H&E Input\n{filenames[i]}", fontsize=10)
        axes[i, 0].axis('off')
        
        # mIHC (label)
        mihc_img = mihc[i].permute(1, 2, 0).numpy()
        axes[i, 1].imshow(mihc_img)
        axes[i, 1].set_title(f"mIHC Label\n{filenames[i]}", fontsize=10)
        axes[i, 1].axis('off')
    
    plt.suptitle(title, fontsize=14, fontweight='bold')
    plt.tight_layout()
    return fig

def check_data_stats(loader, split_name):
    """检查数据统计信息"""
    print(f"\n{'='*60}")
    print(f"数据集统计: {split_name}")
    print(f"{'='*60}")
    
    # 取第一个batch检查
    batch = next(iter(loader))
    he = batch['he']
    mihc = batch['mihc']
    
    print(f"Batch shape:")
    print(f"  H&E:  {he.shape}  (期望: [B, 3, H, W])")
    print(f"  mIHC: {mihc.shape}  (期望: [B, 3, H, W])")
    
    print(f"\n数值范围:")
    print(f"  H&E:  [{he.min():.3f}, {he.max():.3f}]  (期望: [0, 1])")
    print(f"  mIHC: [{mihc.min():.3f}, {mihc.max():.3f}]  (期望: [0, 1])")
    
    print(f"\n通道均值 (H&E):")
    print(f"  R: {he[:, 0].mean():.3f}")
    print(f"  G: {he[:, 1].mean():.3f}")
    print(f"  B: {he[:, 2].mean():.3f}")
    
    print(f"\n通道均值 (mIHC):")
    print(f"  R (panCK): {mihc[:, 0].mean():.3f}")
    print(f"  G (CD3):   {mihc[:, 1].mean():.3f}")
    print(f"  B (DAPI):  {mihc[:, 2].mean():.3f}")
    
    # 检查是否有异常值
    if he.min() < 0 or he.max() > 1:
        print(f"\n⚠️  警告: H&E数值范围异常！")
    if mihc.min() < 0 or mihc.max() > 1:
        print(f"\n⚠️  警告: mIHC数值范围异常！")
    
    print(f"{'='*60}")
    
    return batch

def main():
    # 数据集路径（你的实际路径）
    data_root = "/data/lpc/virtual_staining/HEIHCDIT/data/HEMIT"
    
    print("\n" + "="*80)
    print("HEMIT数据集加载验证".center(80))
    print("="*80)
    
    try:
        # 加载数据（小batch用于测试）
        train_loader, val_loader, test_loader = make_hemit_loaders(
            root=data_root,
            image_size=256,
            batch_size=4,
            num_workers=0  # 使用0避免多进程问题
        )
        
        print("\n✓ 数据加载器创建成功！")
        
        # 检查每个split的数据
        print("\n" + "="*80)
        print("检查训练集...")
        print("="*80)
        train_batch = check_data_stats(train_loader, "Train")
        
        print("\n" + "="*80)
        print("检查验证集...")
        print("="*80)
        val_batch = check_data_stats(val_loader, "Val")
        
        print("\n" + "="*80)
        print("检查测试集...")
        print("="*80)
        test_batch = check_data_stats(test_loader, "Test")
        
        # 可视化样本
        print("\n" + "="*80)
        print("生成可视化图...")
        print("="*80)
        
        fig1 = visualize_batch(train_batch, "训练集样本")
        fig1.savefig("check_train_samples.png", dpi=150, bbox_inches='tight')
        print("✓ 保存训练集样本: check_train_samples.png")
        
        fig2 = visualize_batch(test_batch, "测试集样本")
        fig2.savefig("check_test_samples.png", dpi=150, bbox_inches='tight')
        print("✓ 保存测试集样本: check_test_samples.png")
        
        plt.close('all')
        
        # 验证配对一致性
        print("\n" + "="*80)
        print("验证配对一致性...")
        print("="*80)
        
        filenames_train = [batch['filename'] for batch in train_loader][:10]
        print(f"训练集前10个文件名:")
        for i, fnames in enumerate(filenames_train[:3]):
            print(f"  Batch {i}: {fnames}")
        
        print("\n✓ 数据集验证完成！")
        print("\n如果上面没有错误或警告，说明数据加载正常。")
        print("可以开始训练了！")
        
    except FileNotFoundError as e:
        print(f"\n❌ 错误: {e}")
        print("\n请检查:")
        print(f"  1. 数据集路径是否正确: {data_root}")
        print(f"  2. 目录结构是否为:")
        print(f"       {data_root}/train/input/")
        print(f"       {data_root}/train/label/")
        print(f"       {data_root}/val/input/")
        print(f"       {data_root}/val/label/")
        print(f"       {data_root}/test/input/")
        print(f"       {data_root}/test/label/")
    
    except Exception as e:
        print(f"\n❌ 发生错误: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()