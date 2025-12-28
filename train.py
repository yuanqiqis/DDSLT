# train.py (增强版)
import os, argparse, torch, random
import torch.nn.functional as F
from torch import optim
from torchvision.utils import save_image
from tqdm import tqdm

from data import make_loaders
from diffusion import DiffusionScheduler
from losses import structure_loss, style_loss
from models.dual_dit import DualStreamDiT

def set_seed(s=42):
    random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', type=str, required=True)
    ap.add_argument('--image_size', type=int, default=256)
    ap.add_argument('--batch_size', type=int, default=8)
    ap.add_argument('--num_workers', type=int, default=8)
    ap.add_argument('--timesteps', type=int, default=1000)
    ap.add_argument('--pred_type', type=str, default='v', choices=['v', 'eps'])
    ap.add_argument('--dim', type=int, default=384)
    ap.add_argument('--depth', type=int, default=8)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--patch', type=int, default=16)
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--epochs', type=int, default=30)
    ap.add_argument('--out_dir', type=str, default='runs_he2er_enhanced')
    ap.add_argument('--sample_every', type=int, default=500)
    
    # ========== 调整损失权重 ========== #
    ap.add_argument('--lambda_struct', type=float, default=0.3,
                    help='结构损失权重（降低以给风格更多空间）')
    ap.add_argument('--lambda_style', type=float, default=1.5,
                    help='风格损失最终权重（提高到1.5）')
    ap.add_argument('--style_warmup_epochs', type=int, default=3,
                    help='风格warmup延长到3 epoch')
    
    # ========== 新增：两阶段训练 ========== #
    ap.add_argument('--two_stage', action='store_true',
                    help='启用两阶段训练：前10 epoch仅MSE+结构，后续加入风格')
    ap.add_argument('--stage1_epochs', type=int, default=10)

    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    set_seed(42)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    loader = make_loaders(args.data_root, args.image_size, args.batch_size, args.num_workers)

    net = DualStreamDiT(img_size=args.image_size, patch=args.patch, dim=args.dim,
                        depth=args.depth, heads=args.heads).to(device)
    diff = DiffusionScheduler(timesteps=args.timesteps, prediction_type=args.pred_type).to(device)
    opt = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.999))
    
    # Cosine学习率调度（帮助后期精调）
    scheduler = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs, eta_min=1e-6)
    scaler = torch.cuda.amp.GradScaler(enabled=True)

    def get_style_lambda(epoch: int):
        # 两阶段模式
        if args.two_stage:
            if epoch < args.stage1_epochs:
                return 0.0  # 第一阶段不用风格损失
            else:
                # 第二阶段快速warmup
                warmup = min((epoch - args.stage1_epochs + 1) / 3.0, 1.0)
                return args.lambda_style * warmup
        
        # 标准warmup
        if args.style_warmup_epochs <= 0:
            return args.lambda_style
        if epoch < args.style_warmup_epochs:
            base = 0.3 * args.lambda_style  # 从更低起步
            ratio = (epoch + 1) / float(args.style_warmup_epochs)
            return base + (args.lambda_style - base) * ratio
        return args.lambda_style

    step = 0
    for epoch in range(args.epochs):
        lam_style_now = get_style_lambda(epoch)
        desc = f"Epoch {epoch+1}/{args.epochs} (λ_s={args.lambda_struct:.2f}, λ_style={lam_style_now:.2f})"
        pbar = tqdm(loader, desc=desc)

        for batch in pbar:
            he = batch['he'].to(device)
            er = batch['er'].to(device)

            B = he.size(0)
            t = torch.randint(0, args.timesteps, (B,), device=device, dtype=torch.long)
            noise = torch.randn_like(he)
            x_t = diff.add_noise(he, noise, t)

            with torch.cuda.amp.autocast(enabled=True):
                # 模型返回pred + 中间特征 + 风格向量
                model_output = net(x_t, er, t)
                # 解包输出（兼容旧版单返回值）
                if isinstance(model_output, tuple):
                    out, mid_feats, style_vec = model_output
                else:
                    out = model_output
                    mid_feats, style_vec = None, None
                
                target = diff.target_from(he, noise, t)
                loss_diff = F.mse_loss(out, target)

                eps, x0_pred = diff.preds_to_eps_x0(out, x_t, t)

                loss_struct = structure_loss(he, x0_pred)
                loss_style_ = style_loss(er, x0_pred) if lam_style_now > 0 else 0.0

                loss = loss_diff + args.lambda_struct * loss_struct
                if lam_style_now > 0:
                    loss = loss + lam_style_now * loss_style_

            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            # 梯度裁剪（稳定训练）
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=1.0)
            scaler.step(opt)
            scaler.update()

            if step % args.sample_every == 0:
                grid = torch.cat([he[:4], x0_pred[:4].clamp(0, 1), er[:4]], dim=0)
                save_image(grid, os.path.join(args.out_dir, f"train_step{step:06d}.png"), nrow=4)

            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                diff=f"{loss_diff.item():.4f}",
                struct=f"{loss_struct.item():.4f}",
                style=f"{loss_style_.item() if isinstance(loss_style_, torch.Tensor) else 0:.4f}"
            )
            step += 1

        scheduler.step()  # 学习率衰减
        torch.save(net.state_dict(), os.path.join(args.out_dir, f"ckpt_epoch{epoch+1}.pt"))

if __name__ == "__main__":
    main()