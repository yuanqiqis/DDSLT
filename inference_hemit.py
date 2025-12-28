# inference_hemit.py - 推理脚本（DDIM加速采样）
import os, argparse, torch
import torch.nn.functional as F
from torchvision.utils import save_image
from tqdm import tqdm
import numpy as np
import logging  # 新增导入

from data_hemit import make_hemit_loaders
from diffusion import DiffusionScheduler
from models.dual_dit_supervised import DualStreamDiT_Enhanced  # 修改：使用增强版模型

def ddim_sample(net, he_image, diff, steps=50, eta=0.0, use_self_reference=True):
    shape = he_image.shape
    x_t = torch.randn(shape, device=he_image.device)  # 从纯噪声起始
    timesteps = torch.linspace(diff.T - 1, 0, steps + 1).long().to(he_image.device)
    alphas_cumprod = diff.alphas_cumprod.to(he_image.device)
    B = he_image.size(0)

    # 初始化ref：用HE暖启动
    mihc_ref = he_image.clone() if use_self_reference else he_image

    net.eval()
    with torch.no_grad():
        for i in range(steps):
            t = timesteps[i].repeat(B)
            t_next = timesteps[i + 1].repeat(B)

            # 使用mihc_ref作为条件（渐进更新）
            model_output = net(x_t, mihc_ref, t)
            
            if torch.isnan(model_output).any():
                print(f"警告: 模型输出包含NaN! step={i}")
                break
            
            eps, x0_pred = diff.preds_to_eps_x0(model_output, x_t, t)
            
            if torch.isnan(x0_pred).any():
                print(f"警告: x0_pred包含NaN! step={i}")
                break
            
            alpha_t = alphas_cumprod[t.long()].view(-1, 1, 1, 1)
            alpha_t_next = alphas_cumprod[t_next.long()].view(-1, 1, 1, 1)
            sigma_t = eta * torch.sqrt((1 - alpha_t_next) / (1 - alpha_t) * (1 - alpha_t / alpha_t_next))
            sigma_t = sigma_t.view(-1, 1, 1, 1)

            c1 = torch.sqrt(1 - alpha_t_next - sigma_t ** 2).view(-1, 1, 1, 1)
            c2 = torch.sqrt(alpha_t_next).view(-1, 1, 1, 1)

            x_t = c2 * x0_pred + c1 * x_t + sigma_t * torch.randn_like(x_t)
            x_t = torch.clamp(x_t, -1.0, 1.0)
                
            # 渐进自引用（新增）
            if use_self_reference:
                alpha = 0.9  # 衰减
                mihc_ref = alpha * mihc_ref + (1 - alpha) * x0_pred.clamp(0, 1)

    return x_t.clamp(0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data_root', type=str, required=True)
    ap.add_argument('--checkpoint', type=str, required=True, help='模型checkpoint路径')
    ap.add_argument('--output_dir', type=str, default='results_hemit_enhanced')
    ap.add_argument('--split', type=str, default='test', choices=['val', 'test'])
    
    # 模型参数（需与训练时一致）
    ap.add_argument('--image_size', type=int, default=256)
    ap.add_argument('--batch_size', type=int, default=4)
    ap.add_argument('--dim', type=int, default=384)
    ap.add_argument('--depth', type=int, default=8)
    ap.add_argument('--heads', type=int, default=8)
    ap.add_argument('--patch', type=int, default=16)
    
    # 采样参数
    ap.add_argument('--timesteps', type=int, default=1000)
    ap.add_argument('--sampling_steps', type=int, default=50, 
                    help='DDIM采样步数（50-100推荐，越大越慢）')
    ap.add_argument('--eta', type=float, default=0.0,
                    help='DDIM随机性（0=确定性，1=DDPM）')
    ap.add_argument('--use_self_reference', action='store_true', default=True,
                    help='使用自引用策略（默认开启）')
    
    args = ap.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(os.path.join(args.output_dir, 'predictions'), exist_ok=True)

    # 新增：配置日志
    logging.basicConfig(
        filename=os.path.join(args.output_dir, 'inference_log.txt'),
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    logger = logging.getLogger()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # 加载数据
    _, val_loader, test_loader = make_hemit_loaders(
        args.data_root, args.image_size, args.batch_size, num_workers=4
    )
    loader = test_loader if args.split == 'test' else val_loader
    load_msg = f"✓ 加载{args.split}集: {len(loader.dataset)} samples"
    logger.info(load_msg)
    print(load_msg)
    
    # ========== 修改：加载增强版模型 ========== #
    net = DualStreamDiT_Enhanced(
        img_size=args.image_size,
        patch=args.patch,
        dim=args.dim,
        depth=args.depth,
        heads=args.heads
    ).to(device)
    
    ckpt = torch.load(args.checkpoint, map_location=device)
    if 'model_state_dict' in ckpt:
        net.load_state_dict(ckpt['model_state_dict'])
    else:
        net.load_state_dict(ckpt)
    model_msg = f"✓ 加载模型: {args.checkpoint}"
    logger.info(model_msg)
    print(model_msg)
    
    diff = DiffusionScheduler(timesteps=args.timesteps, prediction_type='v').to(device)
    
    # ========== 推理 ========== #
    net.eval()
    all_preds = []
    all_gts = []
    all_hes = []
    
    for batch_idx, batch in enumerate(tqdm(loader, desc="推理中")):
        he = batch['he'].to(device)
        mihc_gt = batch['mihc'].to(device)
        filenames = batch['filename']
        
        # DDIM采样
        pred_mihc = ddim_sample(
            net, he, diff,
            steps=args.sampling_steps,
            eta=args.eta,
            use_self_reference=args.use_self_reference
        )
        
        # 检查预测结果
        if torch.isnan(pred_mihc).any():
            nan_msg = f"警告: 预测结果包含NaN! batch={batch_idx}"
            logger.warning(nan_msg)
            print(nan_msg)
            continue
        
        # 保存单张图片
        for i in range(he.size(0)):
            fname = filenames[i].replace('.png', '_pred.png')
            save_image(pred_mihc[i], os.path.join(args.output_dir, 'predictions', fname))
        
        # 收集用于评估
        all_preds.append(pred_mihc.cpu())
        all_gts.append(mihc_gt.cpu())
        all_hes.append(he.cpu())
        
        # 每10个batch保存一次对比图
        if batch_idx % 10 == 0:
            grid = torch.cat([he[:4], pred_mihc[:4], mihc_gt[:4]], dim=0)
            save_image(grid, os.path.join(args.output_dir, f'compare_batch{batch_idx}.png'), nrow=4)
    
    # 拼接所有结果
    all_preds = torch.cat(all_preds, dim=0)
    all_gts = torch.cat(all_gts, dim=0)
    all_hes = torch.cat(all_hes, dim=0)
    
    complete_msg = f"\n✓ 推理完成！生成{len(all_preds)}张图像"
    logger.info(complete_msg)
    print(complete_msg)
    save_path_msg = f"结果保存在: {args.output_dir}/predictions/"
    logger.info(save_path_msg)
    print(save_path_msg)
    
    # ========== 计算评估指标 ========== #
    print("\n========== 评估指标 ==========")
    logger.info("\n========== 评估指标 ==========")
    from metrics_hemit import compute_metrics
    metrics = compute_metrics(all_preds, all_gts)
    
    ssim_msg = f"SSIM:  {metrics['ssim']:.4f}"
    psnr_msg = f"PSNR:  {metrics['psnr']:.2f} dB"
    pearson_msg = f"Pearson R: {metrics['pearson']:.4f}"
    mae_msg = f"MAE:   {metrics['mae']:.4f}"
    
    logger.info(ssim_msg)
    logger.info(psnr_msg)
    logger.info(pearson_msg)
    logger.info(mae_msg)
    
    print(ssim_msg)
    print(psnr_msg)
    print(pearson_msg)
    print(mae_msg)
    
    # 保存指标
    import json
    with open(os.path.join(args.output_dir, 'metrics.json'), 'w') as f:
        json.dump(metrics, f, indent=2)
    
    metrics_save_msg = f"\n✓ 指标保存在: {args.output_dir}/metrics.json"
    logger.info(metrics_save_msg)
    print(metrics_save_msg)

if __name__ == "__main__":
    main()