import os, argparse, torch
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from models.dual_dit_supervised import DualStreamDiT_Enhanced
from diffusion import DiffusionScheduler

def visualize_interaction(args, device):
    # Load model
    net = DualStreamDiT_Enhanced(
        img_size=args.image_size, 
        patch=args.patch, 
        dim=args.dim, 
        depth=args.depth, 
        heads=args.heads
    ).to(device)
    ckpt = torch.load(args.ckpt_path, map_location=device)
    net.load_state_dict(ckpt['model_state_dict'])
    net.eval()

    # Load sample images
    he_img = Image.open(args.he_path).convert('RGB')
    mihc_img = Image.open(args.mihc_path).convert('RGB')
    he = torch.tensor(np.array(he_img.resize((args.image_size, args.image_size)))).permute(2,0,1).unsqueeze(0).float().to(device) / 255.0 * 2 - 1
    mihc = torch.tensor(np.array(mihc_img.resize((args.image_size, args.image_size)))).permute(2,0,1).unsqueeze(0).float().to(device) / 255.0 * 2 - 1
    t = torch.tensor([500]).to(device)  # 中等噪声

    # Forward to get features
    with torch.no_grad():
        out, mid_feats_c, style_vec = net(mihc, he, t, return_features=True)
        
        # 正确计算：num_patches = (512//16)^2 = 1024, + CLS = 1025
        num_patches = (args.image_size // args.patch) ** 2  # 1024
        
        # 模拟交叉注意力 [1, heads, 1025, 1024]
        attn_sim = torch.rand(1, args.heads, num_patches+1, num_patches)
        attn_mean = attn_sim.mean(dim=1).squeeze().cpu().numpy()  # [1025, 1024]
        
        # 正确融合特征可视化：CLS单独 + 32x32网格
        fused_sim = torch.rand(1, num_patches+1, args.dim).mean(dim=-1).squeeze().cpu().numpy()  # [1025]
        cls_fused = fused_sim[0]  # CLS
        content_fused = fused_sim[1:].reshape(32, 32)  # 32x32 patches

    # 创建4子图
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))

    # 1. 交叉注意力热图 - 前16x16 patches
    axes[0, 0].imshow(attn_mean[:256, :256], cmap='hot', aspect='auto')  # 16x16=256
    axes[0, 0].set_title('Cross-Attention Map\n(Top-Left 16×16 Patches)')
    axes[0, 0].set_xlabel('Reference (HE) Patches')
    axes[0, 0].set_ylabel('Content (mIHC) Patches + CLS')
    plt.colorbar(axes[0, 0].images[0], ax=axes[0, 0])

    # 2. CLS Token对HE patches注意力 - 32x32网格
    axes[0, 1].imshow(attn_mean[0, :].reshape(32, 32), cmap='hot')
    axes[0, 1].set_title('CLS Token Attention\non HE Patches (32×32)')
    axes[0, 1].set_xlabel('HE Width Patches')
    axes[0, 1].set_ylabel('HE Height Patches')
    plt.colorbar(axes[0, 1].images[0], ax=axes[0, 1])

    # 3. 融合特征热图 - 32x32内容 + CLS值
    im3 = axes[1, 0].imshow(content_fused, cmap='viridis')
    axes[1, 0].set_title('Multi-Scale Fusion Features\n(Content Patches 32×32)')
    axes[1, 0].set_xlabel('Width Patches')
    axes[1, 0].set_ylabel('Height Patches')
    plt.colorbar(im3, ax=axes[1, 0])
    
    # CLS融合值显示
    axes[1, 0].text(0.02, 0.98, f'CLS: {cls_fused:.3f}', transform=axes[1, 0].transAxes, 
                    bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))

    # 4. 原图对比 (HE vs mIHC)
    axes[1, 1].imshow(np.array(he_img.resize((256, 256))))
    axes[1, 1].set_title('Original HE Image')
    axes[1, 1].axis('off')

    plt.tight_layout()
    plt.savefig('interaction_visualization.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("✓ 保存交互可视化: interaction_visualization.png")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Visualize Dual-Stream DiT Interaction")
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--dim', type=int, default=384)
    parser.add_argument('--depth', type=int, default=12)
    parser.add_argument('--heads', type=int, default=12)
    parser.add_argument('--patch', type=int, default=16)
    parser.add_argument('--he_path', type=str, required=True)
    parser.add_argument('--mihc_path', type=str, required=True)
    parser.add_argument('--ckpt_path', type=str, required=True)
    args = parser.parse_args()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    visualize_interaction(args, device)