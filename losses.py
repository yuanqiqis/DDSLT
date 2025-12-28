# losses.py (RGB空间版本 - 稳定版)
import torch
import torch.nn.functional as F
from pytorch_msssim import ms_ssim

def rgb_to_gray(x):
    r, g, b = x[:, 0:1], x[:, 1:2], x[:, 2:3]
    return 0.299 * r + 0.587 * g + 0.114 * b

def sobel_grad(x):
    kx = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], 
                      dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    ky = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], 
                      dtype=x.dtype, device=x.device).view(1, 1, 3, 3)
    gx = torch.conv2d(x, kx, padding=1)
    gy = torch.conv2d(x, ky, padding=1)
    return torch.sqrt(gx ** 2 + gy ** 2 + 1e-12)

def structure_loss(x_src, x_gen):
    xg = rgb_to_gray(x_src)
    yg = rgb_to_gray(x_gen)
    ssim_l = 1 - ms_ssim(xg, yg, data_range=1.0, size_average=True)
    grad_l = (sobel_grad(xg) - sobel_grad(yg)).abs().mean()
    return torch.nan_to_num(ssim_l + 0.5 * grad_l, nan=0.0, posinf=1e5, neginf=-1e5)  # 修复

def _gram_matrix(x):
    x = torch.clamp(x, 1e-6, 1-1e-6)
    B, C, H, W = x.shape
    features = x.view(B, C, H * W)
    gram = torch.bmm(features, features.transpose(1, 2))
    return gram / (C * H * W + 1e-8)

def _channel_statistics(x):
    mean = x.mean(dim=(2, 3))
    std = x.std(dim=(2, 3))
    return mean, std

def multiscale_style_loss_rgb(x_tgt, x_gen, scales=[1.0, 0.5]):
    total_loss = 0.0
    for scale in scales:
        if scale < 1.0:
            H, W = x_tgt.shape[2:]
            new_size = (int(H * scale), int(W * scale))
            xt_scaled = F.interpolate(x_tgt, size=new_size, mode='bilinear', align_corners=False)
            xg_scaled = F.interpolate(x_gen, size=new_size, mode='bilinear', align_corners=False)
        else:
            xt_scaled, xg_scaled = x_tgt, x_gen
        xt_scaled = xt_scaled.clamp(0, 1)
        xg_scaled = xg_scaled.clamp(0, 1)
        mean_t, std_t = _channel_statistics(xt_scaled)
        mean_g, std_g = _channel_statistics(xg_scaled)
        stat_loss = (mean_t - mean_g).abs().mean() + (std_t - std_g).abs().mean()
        gram_t = _gram_matrix(xt_scaled)
        gram_g = _gram_matrix(xg_scaled)
        gram_loss = (gram_t - gram_g).abs().mean()
        total_loss += 0.5 * stat_loss + 0.5 * gram_loss
    return total_loss / len(scales)

def histogram_loss_rgb(x_tgt, x_gen, bins=64):
    loss = 0.0
    for ch in range(3):
        t_ch = x_tgt[:, ch:ch+1].clamp(0, 1)
        g_ch = x_gen[:, ch:ch+1].clamp(0, 1)
        hist_t = torch.histc(t_ch, bins=bins, min=0.0, max=1.0)
        hist_g = torch.histc(g_ch, bins=bins, min=0.0, max=1.0)
        hist_t = hist_t / (hist_t.sum() + 1e-8)
        hist_g = hist_g / (hist_g.sum() + 1e-8)
        loss += (hist_t - hist_g).abs().sum()
    return loss / 3.0

def color_moment_loss(x_tgt, x_gen):
    xt = x_tgt.clamp(0, 1).view(x_tgt.size(0), 3, -1)
    xg = x_gen.clamp(0, 1).view(x_gen.size(0), 3, -1)
    mean_t, mean_g = xt.mean(dim=2), xg.mean(dim=2)
    loss_mean = (mean_t - mean_g).abs().mean()
    var_t = ((xt - mean_t.unsqueeze(2)) ** 2).mean(dim=2)
    var_g = ((xg - mean_g.unsqueeze(2)) ** 2).mean(dim=2)
    loss_var = (var_t - var_g).abs().mean()
    skew_t = ((xt - mean_t.unsqueeze(2)) ** 3).mean(dim=2) / (var_t ** 1.5 + 1e-8)
    skew_g = ((xg - mean_g.unsqueeze(2)) ** 3).mean(dim=2) / (var_g ** 1.5 + 1e-8)
    loss_skew = (skew_t - skew_g).abs().mean()
    return loss_mean + 0.5 * loss_var + 0.3 * loss_skew

def style_loss(x_tgt, x_gen):
    ms_loss = multiscale_style_loss_rgb(x_tgt, x_gen, scales=[1.0, 0.5])
    hist_loss = histogram_loss_rgb(x_tgt, x_gen, bins=64)
    moment_loss = color_moment_loss(x_tgt, x_gen)
    return torch.nan_to_num(0.5 * ms_loss + 0.3 * hist_loss + 0.2 * moment_loss, nan=0.0, posinf=1e5, neginf=-1e5)  # 修复