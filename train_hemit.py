import os, argparse, torch, random
import torch.nn.functional as F
from torch import optim
from torch.utils.data import DataLoader  # 新增导入
from torchvision.utils import save_image
from tqdm import tqdm
import logging

from data_hemit import make_hemit_loaders, HEMITDataset
from diffusion import DiffusionScheduler
from losses import structure_loss, style_loss
from models.dual_dit_supervised import DualStreamDiT_Enhanced

def set_seed(s=42):
    random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

def main():
    ap = argparse.ArgumentParser()
    # 数据
    ap.add_argument('--data_root', type=str, required=True, help='HEMIT数据集根目录')
    ap.add_argument('--recon_root', type=str, default='/data/lpc/virtual_staining/HEIHCDIT/data/HEMIT', help='Recon数据集路径')
    ap.add_argument('--image_size', type=int, default=256, help='图像尺寸（HEMIT原始1024，建议256/512）')
    ap.add_argument('--batch_size', type=int, default=4, help='批量大小（4090建议4-8）')
    ap.add_argument('--num_workers', type=int, default=4)
    
    # 扩散参数
    ap.add_argument('--timesteps', type=int, default=1000)
    ap.add_argument('--pred_type', type=str, default='v', choices=['v', 'eps'])
    
    # 模型架构 - 现在支持增强版的所有参数
    ap.add_argument('--dim', type=int, default=384, help='嵌入维度（384/512/768）')
    ap.add_argument('--depth', type=int, default=8, help='Transformer深度')
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--patch', type=int, default=16, help='patch大小')
    
    # 训练超参
    ap.add_argument('--lr', type=float, default=2e-4)
    ap.add_argument('--epochs', type=int, default=50, help='总训练轮数（HEMIT配对数据可适当增加）')
    ap.add_argument('--warmup_epochs', type=int, default=5, help='学习率warmup')
    ap.add_argument('--out_dir', type=str, default='runs_hemit_enhanced')
    ap.add_argument('--sample_every', type=int, default=500)
    ap.add_argument('--val_every', type=int, default=1, help='每N个epoch验证一次')
    
    # ========== 监督学习损失权重（重要！） ========== #
    ap.add_argument('--lambda_struct', type=float, default=0.5,
                    help='结构损失权重（提高！配对数据需要精确对齐）')
    ap.add_argument('--lambda_style', type=float, default=0.0,
                    help='风格损失权重（降低！监督任务不需要过度风格匹配）')
    ap.add_argument('--lambda_l1', type=float, default=0.3,
                    help='像素级L1损失（新增！监督任务核心）')
    
    # 消融实验 - 现在使用增强版的参数
    ap.add_argument('--no_mihc_condition', action='store_true',
                    help='消融实验：移除mIHC条件（验证双流的必要性）')
    
    args = ap.parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, 'samples'), exist_ok=True)
    set_seed(42)

    # 新增：配置日志
    logging.basicConfig(
        filename=os.path.join(args.out_dir, 'train_log.txt'),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载HEMIT配对数据集
    train_loader, val_loader, test_loader = make_hemit_loaders(
        args.data_root, args.image_size, args.batch_size, args.num_workers
    )
    logger.info(f"✓ 训练集: {len(train_loader.dataset)} samples")
    logger.info(f"✓ 验证集: {len(val_loader.dataset)} samples")
    logger.info(f"✓ 测试集: {len(test_loader.dataset)} samples")
    print(f"✓ 训练集: {len(train_loader.dataset)} samples")  # 保留终端打印
    print(f"✓ 验证集: {len(val_loader.dataset)} samples")
    print(f"✓ 测试集: {len(test_loader.dataset)} samples")

    # 新增：加载recon数据集（split='recon'，train=False无增强）
    recon_ds = HEMITDataset(args.recon_root, args.image_size, train=False, split='recon')
    recon_loader = DataLoader(
        recon_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True  # batch_size=8 for all 8 images
    )
    logger.info(f"✓ 加载recon集: {len(recon_ds)} samples")
    print(f"✓ 加载recon集: {len(recon_ds)} samples")

    # ========== 修改：使用增强版模型 ========== #
    net = DualStreamDiT_Enhanced(
        img_size=args.image_size,
        patch=args.patch,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads,
        use_mihc_condition=not args.no_mihc_condition
    ).to(device)
    
    diff = DiffusionScheduler(timesteps=args.timesteps, prediction_type=args.pred_type).to(device)
    
    # 优化器 - 添加额外的梯度裁剪
    opt = optim.AdamW(net.parameters(), lr=args.lr, weight_decay=1e-2, betas=(0.9, 0.999))
    
    # 学习率调度（Warmup + Cosine Decay）
    def lr_lambda(epoch):
        if epoch < args.warmup_epochs:
            return (epoch + 1) / args.warmup_epochs
        else:
            progress = (epoch - args.warmup_epochs) / (args.epochs - args.warmup_epochs)
            return 0.5 * (1 + torch.cos(torch.tensor(progress * 3.14159)))
    
    scheduler = optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.cuda.amp.GradScaler(enabled=True)

    # ========== 训练循环 ========== #
    step = 0
    best_val_loss = float('inf')
    
    for epoch in range(args.epochs):
        net.train()
        desc = f"Epoch {epoch+1}/{args.epochs} (lr={scheduler.get_last_lr()[0]:.2e})"
        pbar = tqdm(train_loader, desc=desc)
        
        epoch_losses = {'total': 0, 'diff': 0, 'struct': 0, 'style': 0, 'l1': 0}
        
        for batch_idx, batch in enumerate(pbar):
            he = batch['he'].to(device)
            mihc_gt = batch['mihc'].to(device)  # Ground Truth mIHC
            
            B = he.size(0)
            t = torch.randint(0, args.timesteps, (B,), device=device, dtype=torch.long)
            noise = torch.randn_like(he)
            x_t = diff.add_noise(mihc_gt, noise, t)
            
            with torch.cuda.amp.autocast(enabled=True):
                # ========== 关键：训练时使用GT mIHC作为条件 ========== #
                out = net(x_t, he, t, return_features=False)
                
                # 检查输出是否包含NaN
                if torch.isnan(out).any():
                    logger.warning(f"警告: 模型输出包含NaN! step={step}")
                    print(f"警告: 模型输出包含NaN! step={step}")
                    continue
                
                # 扩散损失（MSE）
                target = diff.target_from(mihc_gt, noise, t)
                
                # 检查target是否包含NaN
                if torch.isnan(target).any():
                    logger.warning(f"警告: target包含NaN! step={step}")
                    print(f"警告: target包含NaN! step={step}")
                    continue
                
                loss_diff = F.mse_loss(out, target)
                
                # 从模型输出重建x0
                eps, x0_pred = diff.preds_to_eps_x0(out, x_t, t)
                
                # 检查重建结果
                if torch.isnan(x0_pred).any():
                    logger.warning(f"警告: x0_pred包含NaN! step={step}")
                    print(f"警告: x0_pred包含NaN! step={step}")
                    continue
                
                # 监督学习损失组合
                loss_struct = structure_loss(mihc_gt, x0_pred)  # 结构一致性
                loss_l1 = F.l1_loss(x0_pred, mihc_gt)           # 像素级L1（新增）
                loss_style_ = style_loss(he, x0_pred) if args.lambda_style > 0 else 0.0 # 风格匹配（降低权重）
                
                # 总损失
                loss = (loss_diff + 
                        args.lambda_struct * loss_struct + 
                        args.lambda_l1 * loss_l1 +
                        args.lambda_style * loss_style_)
                
                # 修复NaN/inf问题
                loss = torch.nan_to_num(loss, nan=0.0, posinf=1e5, neginf=-1e5)
                
                # 检查总损失是否为NaN
                if torch.isnan(loss).any() or torch.isinf(loss).any():
                    logger.warning(f"警告: 总损失为NaN或inf! step={step}, loss={loss.item()}")
                    print(f"警告: 总损失为NaN或inf! step={step}, loss={loss.item()}")
                    continue
            
            # 反向传播 - 增强的梯度检查
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            
            # 检查梯度是否包含NaN
            has_nan_grad = False
            for name, param in net.named_parameters():
                if param.grad is not None and torch.isnan(param.grad).any():
                    logger.warning(f"警告: 参数 {name} 的梯度包含NaN")
                    print(f"警告: 参数 {name} 的梯度包含NaN")
                    has_nan_grad = True
                    break
            
            if has_nan_grad:
                logger.info(f"跳过此步更新 (step={step})")
                print(f"跳过此步更新 (step={step})")
                opt.zero_grad(set_to_none=True)  # 清零梯度
                continue
            
            # 梯度裁剪和检查
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(net.parameters(), max_norm=0.5)  # 从1.0紧缩
            scaler.step(opt)
            scaler.update()
            
            # 记录损失
            epoch_losses['total'] += loss.item()
            epoch_losses['diff'] += loss_diff.item()
            epoch_losses['struct'] += loss_struct.item()
            epoch_losses['l1'] += loss_l1.item()
            if isinstance(loss_style_, torch.Tensor):
                epoch_losses['style'] += loss_style_.item()
            else:
                epoch_losses['style'] += loss_style_
            
            # 可视化采样
            if step % args.sample_every == 0:
                with torch.no_grad():
                    grid = torch.cat([
                        he[:4],                    # 条件HE
                        x0_pred[:4].clamp(0, 1),  # 预测mIHC (重建)
                        mihc_gt[:4]               # GT mIHC
                    ], dim=0)
                    save_image(grid, os.path.join(args.out_dir, 'samples', f"train_step{step:06d}.png"), nrow=4)
            
            pbar.set_postfix({
                'loss': f"{loss.item():.4f}",
                'diff': f"{loss_diff.item():.4f}",
                'struct': f"{loss_struct.item():.4f}",
                'l1': f"{loss_l1.item():.4f}"
            })
            step += 1
        
        # Epoch结束统计
        for k in epoch_losses:
            epoch_losses[k] /= len(train_loader)
        
        train_loss_msg = f"\n[Epoch {epoch+1}] Train Loss: {epoch_losses['total']:.4f} " \
                         f"(diff={epoch_losses['diff']:.4f}, struct={epoch_losses['struct']:.4f}, " \
                         f"l1={epoch_losses['l1']:.4f}, style={epoch_losses['style']:.4f})"
        logger.info(train_loss_msg)
        print(train_loss_msg)
        
        # 学习率更新
        scheduler.step()
        
        # ========== 新增：每epoch重建recon数据集 ==========
        net.eval()
        with torch.no_grad():
            for recon_batch in recon_loader:  # Single batch of 8
                he_recon = recon_batch['he'].to(device)
                mihc_gt_recon = recon_batch['mihc'].to(device)
                B_recon = he_recon.size(0)
                
                t_recon = torch.randint(0, args.timesteps, (B_recon,), device=device, dtype=torch.long)
                noise_recon = torch.randn_like(he_recon)
                x_t_recon = diff.add_noise(mihc_gt_recon, noise_recon, t_recon)
                
                out_recon = net(x_t_recon, he_recon, t_recon, return_features=False)
                _, x0_pred_recon = diff.preds_to_eps_x0(out_recon, x_t_recon, t_recon)
                
                # 保存grid（nrow=8）
                grid_recon = torch.cat([he_recon, x0_pred_recon.clamp(0, 1), mihc_gt_recon], dim=0)
                save_image(grid_recon, os.path.join(args.out_dir, 'samples', f"recon_epoch{epoch+1:03d}.png"), nrow=B_recon)
                recon_msg = f"✓ 重建recon数据集并保存: recon_epoch{epoch+1:03d}.png"
                logger.info(recon_msg)
                print(recon_msg)
        net.train()  # 回到训练模式
        
        # ========== 验证 ========== #
        if (epoch + 1) % args.val_every == 0:
            net.eval()
            val_loss = 0.0
            val_count = 0
            
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validation", leave=False):
                    he = batch['he'].to(device)
                    mihc_gt = batch['mihc'].to(device)
                    
                    B = he.size(0)
                    t = torch.randint(0, args.timesteps, (B,), device=device, dtype=torch.long)
                    noise = torch.randn_like(he)
                    x_t = diff.add_noise(mihc_gt, noise, t)
                    
                    out = net(x_t, he, t)
                    target = diff.target_from(mihc_gt, noise, t)
                    
                    # 验证时也要检查NaN
                    if not (torch.isnan(out).any() or torch.isnan(target).any()):
                        val_loss += F.mse_loss(out, target).item()
                        val_count += 1
                
                if val_count > 0:
                    val_loss /= val_count
                    val_loss_msg = f"[Epoch {epoch+1}] Val Loss: {val_loss:.4f}"
                    logger.info(val_loss_msg)
                    print(val_loss_msg)
                    
                    # 保存最佳模型
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        torch.save({
                            'epoch': epoch + 1,
                            'model_state_dict': net.state_dict(),
                            'optimizer_state_dict': opt.state_dict(),
                            'val_loss': val_loss
                        }, os.path.join(args.out_dir, "best_model.pt"))
                        save_msg = f"✓ 保存最佳模型 (val_loss={val_loss:.4f})"
                        logger.info(save_msg)
                        print(save_msg)
                else:
                    skip_msg = f"[Epoch {epoch+1}] Val Loss: 跳过 (NaN detected)"
                    logger.info(skip_msg)
                    print(skip_msg)
            net.train()  # 回到训练模式
        
        # Checkpoint
        torch.save({
            'epoch': epoch + 1,
            'model_state_dict': net.state_dict(),
            'optimizer_state_dict': opt.state_dict(),
            'scheduler_state_dict': scheduler.state_dict(),
            'loss': epoch_losses['total'],
            'val_loss': val_loss if 'val_loss' in locals() else float('inf')
        }, os.path.join(args.out_dir, f"ckpt_epoch{epoch+1}.pt"))

    print("\n✓ 训练完成！")
    print(f"最佳验证损失: {best_val_loss:.4f}")
    logger.info("\n✓ 训练完成！")
    logger.info(f"最佳验证损失: {best_val_loss:.4f}")

if __name__ == "__main__":
    main()