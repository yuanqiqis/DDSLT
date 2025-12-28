# metrics_hemit.py - HEMIT论文评估指标
import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from scipy.stats import pearsonr

def compute_ssim(pred, gt):
    """
    计算SSIM（Structural Similarity Index Measure）
    
    Args:
        pred: [B, 3, H, W] 预测图像 in [0,1]
        gt:   [B, 3, H, W] GT图像 in [0,1]
    
    Returns:
        ssim_mean: float - 平均SSIM
        ssim_per_channel: dict - 各通道SSIM
    """
    pred_np = pred.numpy().transpose(0, 2, 3, 1)  # B,H,W,3
    gt_np = gt.numpy().transpose(0, 2, 3, 1)
    
    ssim_scores = []
    ssim_channels = {'R': [], 'G': [], 'B': []}
    
    for i in range(len(pred_np)):
        # 整体SSIM
        score = ssim(gt_np[i], pred_np[i], multichannel=True, 
                     data_range=1.0, channel_axis=2)
        ssim_scores.append(score)
        
        # 各通道SSIM（HEMIT论文按通道报告：DAPI/CD3/panCK）
        for ch_idx, ch_name in enumerate(['R', 'G', 'B']):
            ch_score = ssim(gt_np[i, :, :, ch_idx], pred_np[i, :, :, ch_idx], 
                           data_range=1.0)
            ssim_channels[ch_name].append(ch_score)
    
    result = {
        'ssim_mean': np.mean(ssim_scores),
        'ssim_std': np.std(ssim_scores),
        'ssim_R': np.mean(ssim_channels['R']),  # panCK
        'ssim_G': np.mean(ssim_channels['G']),  # CD3
        'ssim_B': np.mean(ssim_channels['B'])   # DAPI
    }
    
    return result


def compute_psnr(pred, gt):
    """
    计算PSNR（Peak Signal-to-Noise Ratio）
    
    Returns:
        psnr_mean: float - 平均PSNR (dB)
        psnr_per_channel: dict - 各通道PSNR
    """
    pred_np = pred.numpy().transpose(0, 2, 3, 1)
    gt_np = gt.numpy().transpose(0, 2, 3, 1)
    
    psnr_scores = []
    psnr_channels = {'R': [], 'G': [], 'B': []}
    
    for i in range(len(pred_np)):
        # 整体PSNR
        score = psnr(gt_np[i], pred_np[i], data_range=1.0)
        psnr_scores.append(score)
        
        # 各通道PSNR
        for ch_idx, ch_name in enumerate(['R', 'G', 'B']):
            ch_score = psnr(gt_np[i, :, :, ch_idx], pred_np[i, :, :, ch_idx], 
                           data_range=1.0)
            psnr_channels[ch_name].append(ch_score)
    
    result = {
        'psnr_mean': np.mean(psnr_scores),
        'psnr_std': np.std(psnr_scores),
        'psnr_R': np.mean(psnr_channels['R']),
        'psnr_G': np.mean(psnr_channels['G']),
        'psnr_B': np.mean(psnr_channels['B'])
    }
    
    return result


def compute_pearson(pred, gt):
    """
    计算Pearson相关系数（整体像素级相关性）
    
    HEMIT论文关注各通道的Pearson R：
    - DAPI (蓝色)
    - CD3 (绿色) ← 最具挑战性
    - panCK (红色)
    
    Returns:
        pearson_mean: float - 平均相关系数
        pearson_per_channel: dict - 各通道相关系数
    """
    pred_flat = pred.numpy().reshape(pred.size(0), 3, -1)  # B,3,HW
    gt_flat = gt.numpy().reshape(gt.size(0), 3, -1)
    
    pearson_channels = {'R': [], 'G': [], 'B': []}
    pearson_overall = []
    
    for i in range(len(pred_flat)):
        # 整体相关性
        pred_vec = pred_flat[i].flatten()
        gt_vec = gt_flat[i].flatten()
        r, _ = pearsonr(pred_vec, gt_vec)
        pearson_overall.append(r)
        
        # 各通道相关性
        for ch_idx, ch_name in enumerate(['R', 'G', 'B']):
            r_ch, _ = pearsonr(pred_flat[i, ch_idx], gt_flat[i, ch_idx])
            pearson_channels[ch_name].append(r_ch)
    
    result = {
        'pearson_mean': np.mean(pearson_overall),
        'pearson_std': np.std(pearson_overall),
        'pearson_R': np.mean(pearson_channels['R']),   # panCK
        'pearson_G': np.mean(pearson_channels['G']),   # CD3（关键！）
        'pearson_B': np.mean(pearson_channels['B'])    # DAPI
    }
    
    return result


def compute_mae(pred, gt):
    """计算平均绝对误差（MAE）"""
    mae = torch.mean(torch.abs(pred - gt)).item()
    
    # 各通道MAE
    mae_r = torch.mean(torch.abs(pred[:, 0] - gt[:, 0])).item()
    mae_g = torch.mean(torch.abs(pred[:, 1] - gt[:, 1])).item()
    mae_b = torch.mean(torch.abs(pred[:, 2] - gt[:, 2])).item()
    
    return {
        'mae_mean': mae,
        'mae_R': mae_r,
        'mae_G': mae_g,
        'mae_B': mae_b
    }


def compute_metrics(pred, gt):
    """
    综合计算所有HEMIT论文指标
    
    Args:
        pred: [B, 3, H, W] torch.Tensor in [0,1]
        gt:   [B, 3, H, W] torch.Tensor in [0,1]
    
    Returns:
        metrics: dict - 所有指标
    """
    # 确保在CPU上且值域正确
    pred = pred.clamp(0, 1).cpu()
    gt = gt.clamp(0, 1).cpu()
    
    # 计算各指标
    ssim_metrics = compute_ssim(pred, gt)
    psnr_metrics = compute_psnr(pred, gt)
    pearson_metrics = compute_pearson(pred, gt)
    mae_metrics = compute_mae(pred, gt)
    
    # 合并结果
    metrics = {
        # HEMIT论文主要指标（用于对比Table 2）
        'ssim': ssim_metrics['ssim_mean'],
        'psnr': psnr_metrics['psnr_mean'],
        'pearson': pearson_metrics['pearson_mean'],
        'mae': mae_metrics['mae_mean'],
        
        # 分通道详细结果
        'ssim_per_channel': {
            'panCK': ssim_metrics['ssim_R'],
            'CD3': ssim_metrics['ssim_G'],
            'DAPI': ssim_metrics['ssim_B']
        },
        'psnr_per_channel': {
            'panCK': psnr_metrics['psnr_R'],
            'CD3': psnr_metrics['psnr_G'],
            'DAPI': psnr_metrics['psnr_B']
        },
        'pearson_per_channel': {
            'panCK': pearson_metrics['pearson_R'],
            'CD3': pearson_metrics['pearson_G'],
            'DAPI': pearson_metrics['pearson_B']
        }
    }
    
    return metrics


def print_metrics_table(metrics, method_name="Ours"):
    """
    格式化输出与HEMIT论文Table 2一致的指标表格
    
    Table 2格式：
    Methods | SSIM (DAPI/CD3/panCK/Avg) | Pearson R (DAPI/CD3/panCK/Avg) | PSNR (dB)
    """
    print("\n" + "="*80)
    print(f"Method: {method_name}")
    print("="*80)
    
    # SSIM
    print(f"SSIM:     DAPI={metrics['ssim_per_channel']['DAPI']:.3f}  "
          f"CD3={metrics['ssim_per_channel']['CD3']:.3f}  "
          f"panCK={metrics['ssim_per_channel']['panCK']:.3f}  "
          f"Avg={metrics['ssim']:.3f}")
    
    # Pearson R
    print(f"Pearson:  DAPI={metrics['pearson_per_channel']['DAPI']:.3f}  "
          f"CD3={metrics['pearson_per_channel']['CD3']:.3f}  "
          f"panCK={metrics['pearson_per_channel']['panCK']:.3f}  "
          f"Avg={metrics['pearson']:.3f}")
    
    # PSNR
    print(f"PSNR:     DAPI={metrics['psnr_per_channel']['DAPI']:.2f}  "
          f"CD3={metrics['psnr_per_channel']['CD3']:.2f}  "
          f"panCK={metrics['psnr_per_channel']['panCK']:.2f}  "
          f"Avg={metrics['psnr']:.2f} dB")
    
    print("="*80)
    
    # 与论文baseline对比
    print("\n对比论文SOTA (Table 2):")
    print("  论文最佳 (Ours): SSIM=0.875, Pearson=0.746, PSNR=29.886")
    print("  pix2pixHD:      SSIM=0.858, Pearson=0.731, PSNR=29.471")
    
    # 计算相对提升
    paper_best_ssim = 0.875
    paper_best_pearson = 0.746
    paper_best_psnr = 29.886
    
    ssim_diff = metrics['ssim'] - paper_best_ssim
    pearson_diff = metrics['pearson'] - paper_best_pearson
    psnr_diff = metrics['psnr'] - paper_best_psnr
    
    print(f"\n相对论文最佳的差异:")
    print(f"  SSIM:    {ssim_diff:+.3f} ({'✓ 超越' if ssim_diff > 0 else '✗ 低于'})")
    print(f"  Pearson: {pearson_diff:+.3f} ({'✓ 超越' if pearson_diff > 0 else '✗ 低于'})")
    print(f"  PSNR:    {psnr_diff:+.2f} dB ({'✓ 超越' if psnr_diff > 0 else '✗ 低于'})")
    print("="*80 + "\n")


# ========== 使用示例 ========== #
if __name__ == "__main__":
    # 示例：随机生成测试数据
    pred = torch.rand(100, 3, 256, 256)  # 100张预测图
    gt = torch.rand(100, 3, 256, 256)    # 100张GT图
    
    metrics = compute_metrics(pred, gt)
    print_metrics_table(metrics, method_name="双流DiT (测试)")