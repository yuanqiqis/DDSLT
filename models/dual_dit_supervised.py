# models/dual_dit_supervised.py - 修复版增强双流DiT
import math, torch
import torch.nn as nn
from einops import rearrange

def sinusoidal_embedding(t, dim):
    device = t.device
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(0, half, device=device) / half)
    args = t.float().unsqueeze(-1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
    if dim % 2 == 1: emb = torch.nn.functional.pad(emb, (0,1))
    return emb

class PatchEmbed(nn.Module):
    def __init__(self, in_ch=3, dim=384, patch=16):
        super().__init__()
        self.patch = patch
        self.proj = nn.Conv2d(in_ch, dim, kernel_size=patch, stride=patch)
    def forward(self, x):
        x = self.proj(x)
        x = rearrange(x, 'b c h w -> b (h w) c')
        return x

class MLP(nn.Module):
    def __init__(self, dim, ratio=4):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim*ratio), nn.GELU(), nn.Linear(dim*ratio, dim))
    def forward(self, x): return self.net(x)

# ========== 1. 增强跨域注意力 ==========
class EnhancedCrossAttention(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        self.dim = dim
        self.heads = heads
        self.scale = (dim // heads) ** -0.5
        
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        
        self.to_out = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        
        self.eps = 1e-6
        
    def forward(self, x_query, x_kv, mask=None):
        B, N, D = x_query.shape  # N = query_len (e.g., 1025 for HE)
        M = x_kv.shape[1]      # M = kv_len (e.g., 1024 for mIHC)
        
        # 多头投影
        q = self.to_q(x_query).view(B, N, self.heads, -1).transpose(1, 2)  # [B, H, N, D//H]
        k = self.to_k(x_kv).view(B, M, self.heads, -1).transpose(1, 2)     # [B, H, M, D//H]
        v = self.to_v(x_kv).view(B, M, self.heads, -1).transpose(1, 2)     # [B, H, M, D//H]
        
        # 缩放点积注意力
        dots = torch.matmul(q, k.transpose(-1, -2)) * self.scale  # [B, H, N, M]
        
        if mask is not None:
            mask = mask.unsqueeze(1).unsqueeze(1)  # [B, 1, 1, N] - 但若mask for query, 需调整为kv if needed
            dots.masked_fill_(~mask.bool(), float('-inf'))
        
        attn = torch.softmax(dots, dim=-1)
        attn = self.dropout(attn)
        
        out = torch.matmul(attn, v)  # [B, H, N, D//H]
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        
        out = self.to_out(out)
        return out

class CrossDomainBlock(nn.Module):
    def __init__(self, dim, heads=8, dropout=0.1):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=1e-6)
        self.ln2 = nn.LayerNorm(dim, eps=1e-6)
        self.ln3 = nn.LayerNorm(dim, eps=1e-6)
        self.ln4 = nn.LayerNorm(dim, eps=1e-6)  # 新增 for rev

        self.self_attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.cross_attn = EnhancedCrossAttention(dim, heads, dropout)
        self.cross_attn_rev = EnhancedCrossAttention(dim, heads, dropout)  # 新增反向

        self.mlp = MLP(dim)
        self.dropout = nn.Dropout(dropout)
        self.gamma_cross = nn.Parameter(torch.ones(1) * 0.1)
        self.gamma_self = nn.Parameter(torch.ones(1) * 0.1)
        self.gamma_rev = nn.Parameter(torch.ones(1) * 0.1)  # 新增反向gamma

    def forward(self, x_c, x_s):
        x_c_norm = self.ln1(x_c)
        self_out, _ = self.self_attn(x_c_norm, x_c_norm, x_c_norm)
        x_c = x_c + self.dropout(self_out) * self.gamma_self

        x_s_norm = self.ln2(x_s)
        cross_out = self.cross_attn(x_c, x_s_norm)
        x_c = x_c + self.dropout(cross_out) * self.gamma_cross

        # 新增反向跨域
        x_c_norm_rev = self.ln4(x_c)  # 更新后x_c
        cross_out_rev = self.cross_attn_rev(x_s, x_c_norm_rev)
        x_s = x_s + self.dropout(cross_out_rev) * self.gamma_rev

        x_c_norm = self.ln3(x_c)
        mlp_out = self.mlp(x_c_norm)
        x_c = x_c + self.dropout(mlp_out)

        return x_c, x_s  # 返回两者

# ========== 2. 多尺度特征融合 ==========
class MultiScaleFeatureFusion(nn.Module):
    """
    多尺度特征融合模块
    在不同深度提取mIHC特征，进行层次化融合
    """
    def __init__(self, dim, num_scales=3):
        super().__init__()
        self.num_scales = num_scales
        self.dim = dim
        
        # 不同尺度的特征投影
        self.scale_projections = nn.ModuleList([
            nn.Sequential(
                nn.Linear(dim, dim // 2),
                nn.LayerNorm(dim // 2),
                nn.GELU(),
                nn.Linear(dim // 2, dim)
            ) for _ in range(num_scales)
        ])
        
        # 尺度融合权重
        self.scale_weights = nn.Parameter(torch.ones(num_scales))
        self.fusion_norm = nn.LayerNorm(dim)
        
        # 门控机制
        self.gate = nn.Sequential(
            nn.Linear(dim * 2, dim),
            nn.Sigmoid()
        )
    
    def forward(self, content_features, ref_features_list):
        """
        Args:
            content_features: [B, N, D] - mIHC特征
            ref_features_list: List[[B, N, D]] - 不同尺度的HE特征
        """
        B, N, D = content_features.shape
        
        # 处理多尺度特征
        fused_features = torch.zeros_like(content_features)
        total_weight = 0
        
        for i, ref_feat in enumerate(ref_features_list[:self.num_scales]):
            # 尺度特定投影
            proj_feat = self.scale_projections[i](ref_feat)
            
            # 计算门控权重
            gate_input = torch.cat([content_features, proj_feat], dim=-1)
            gate_weight = self.gate(gate_input)
            
            # 加权融合
            scale_weight = torch.softmax(self.scale_weights, dim=0)[i]
            fused_features = fused_features + scale_weight * gate_weight * proj_feat
            total_weight = total_weight + scale_weight
        
        # 归一化和残差连接
        fused_features = fused_features / (total_weight + 1e-8)
        fused_features = self.fusion_norm(fused_features)
        
        return content_features + fused_features

# ========== 3. 动态权重分配 ==========
class DynamicWeightModule(nn.Module):
    """
    动态权重分配模块
    根据时间步和特征状态动态调整融合权重
    """
    def __init__(self, dim, t_dim=256):
        super().__init__()
        self.dim = dim
        
        # 时间步编码处理
        self.time_processor = nn.Sequential(
            nn.Linear(t_dim, dim // 2),
            nn.GELU(),
            nn.Linear(dim // 2, dim),
            nn.Sigmoid()  # 确保权重在[0,1]之间
        )
        
        # 特征状态编码
        self.feature_processor = nn.Sequential(
            nn.Linear(dim, dim // 4),
            nn.GELU(),
            nn.Linear(dim // 4, 3),  # [cross_weight, ada_weight, residual_weight]
            nn.Softmax(dim=-1)
        )
        
        # 全局权重调节器
        self.global_scale = nn.Parameter(torch.ones(1) * 0.1)
        
    def forward(self, content_features, time_emb, ref_features=None):
        """
        Args:
            content_features: [B, N, D] - mIHC特征
            time_emb: [B, t_dim] - 时间步嵌入
            ref_features: [B, N, D] - HE特征
        """
        B, N, D = content_features.shape
        
        # 时间步权重
        time_weight = self.time_processor(time_emb).unsqueeze(1)  # [B, 1, D]
        
        # 特征状态权重
        feat_stat = content_features.mean(dim=1)  # [B, D] - 全局特征统计
        feat_weights = self.feature_processor(feat_stat).unsqueeze(1)  # [B, 1, 3]
        
        # 动态权重计算
        cross_weight = feat_weights[:, :, 0:1] * time_weight  # [B, 1, D]
        ada_weight = feat_weights[:, :, 1:2] * time_weight
        residual_weight = feat_weights[:, :, 2:3] * time_weight
        
        # 应用全局缩放
        cross_weight = cross_weight * self.global_scale
        ada_weight = ada_weight * self.global_scale
        residual_weight = residual_weight * self.global_scale
        
        return {
            'cross': cross_weight,
            'ada': ada_weight, 
            'residual': residual_weight
        }

class StableAdaLNBlock(nn.Module):
    """
    稳定版AdaLN块，防止数值爆炸
    """
    def __init__(self, dim, heads=8):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.sa = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim, eps=1e-6, elementwise_affine=False)
        self.mlp = MLP(dim)
        
        self.adaLN_mlp = nn.Sequential(
            nn.SiLU(),
            nn.Linear(dim, 4*dim)
        )
        
        # 稳定性参数
        self.max_scale = 2.0  # 限制缩放范围
        self.eps = 1e-8
        
    def forward(self, x, style_emb):
        B = x.size(0)
        ada_params = self.adaLN_mlp(style_emb).view(B, 4, -1)
        scale1, shift1, scale2, shift2 = ada_params.chunk(4, dim=1)
        
        # 限制缩放范围防止数值爆炸
        scale1 = torch.tanh(scale1) * self.max_scale
        scale2 = torch.tanh(scale2) * self.max_scale
        shift1 = shift1
        shift2 = shift2
        
        # LayerNorm + AdaLN
        h = self.ln1(x)
        h = h * (1 + scale1) + shift1
        # 修复：确保输入是3D张量
        h_attn, _ = self.sa(h, h, h)
        x = x + h_attn
        
        h = self.ln2(x)
        h = h * (1 + scale2) + shift2
        x = x + self.mlp(h)
        return x

class DualStreamDiT_Enhanced(nn.Module):
    def __init__(self, img_size=256, patch=16, dim=384, depth=8, heads=8, 
                 depth_style=None, cross_layers=None, pred_channels=3,
                 use_mihc_condition=True):
        super().__init__()
        self.img_size = img_size
        self.patch = patch
        self.num_patches = (img_size//patch)**2
        self.dim = dim
        self.depth = depth
        self.use_mihc_condition = use_mihc_condition
        
        depth_style = depth_style or depth
        cross_layers = cross_layers or list(range(depth//2, depth))
        
        # Patch Embedding
        self.embed_c = PatchEmbed(3, dim, patch)  # mIHC (content)
        self.embed_s = PatchEmbed(3, dim, patch)  # HE (style/reference)
        self.pos_c = nn.Parameter(torch.zeros(1, self.num_patches + 1, dim))  # mIHC with cls
        self.pos_s = nn.Parameter(torch.zeros(1, self.num_patches, dim))     # HE without cls
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))  # mIHC cls
        
        # 时间/域嵌入
        self.t_mlp = nn.Sequential(nn.Linear(dim, dim*4), nn.SiLU(), nn.Linear(dim*4, dim))
        self.d_embed = nn.Embedding(2, dim)
        
        # 动态权重/多尺度融合不变
        self.dynamic_weights = DynamicWeightModule(dim, dim)
        self.multiscale_fusion = MultiScaleFeatureFusion(dim, num_scales=3)
        
        # mIHC内容流
        self.blocks_c = nn.ModuleList()
        for i in range(depth):
            if i in cross_layers and use_mihc_condition:
                self.blocks_c.append(CrossDomainBlock(dim, heads))
            else:
                self.blocks_c.append(StableAdaLNBlock(dim, heads))
        
        # HE参考流：StableAdaLNBlock
        self.blocks_s = nn.ModuleList([StableAdaLNBlock(dim, heads) for _ in range(depth_style)])
        
        # 风格聚合
        self.style_pool = nn.Sequential(
            nn.Linear(dim, dim),
            nn.LayerNorm(dim, eps=1e-6)
        )
        
        # 输出头：增强U-Net decoder（多层upsample到full size）
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(dim, dim//2, kernel_size=4, stride=2, padding=1),  # 32->64
            nn.GELU(),
            nn.ConvTranspose2d(dim//2, dim//4, kernel_size=4, stride=2, padding=1),  # 64->128
            nn.GELU(),
            nn.ConvTranspose2d(dim//4, dim//8, kernel_size=4, stride=2, padding=1),  # 128->256
            nn.GELU(),
            nn.ConvTranspose2d(dim//8, pred_channels, kernel_size=4, stride=2, padding=1)  # 256->512
        )
        
        # 初始化
        nn.init.trunc_normal_(self.pos_c, std=0.02)
        nn.init.trunc_normal_(self.pos_s, std=0.02)
        nn.init.trunc_normal_(self.cls_token, std=0.02)
    
    def _tok(self, x, t, domain_id, for_style=False):
        embed = self.embed_s if for_style else self.embed_c
        tok = embed(x)  # [B, N, D], N=1024
        
        B, N, D = tok.shape
        if not for_style:  # mIHC (content) 加cls
            cls = self.cls_token.repeat(B, 1, 1)
            tok = torch.cat([cls, tok], dim=1)  # [B, 1025, D]
            tok = tok + self.pos_c
        else:  # HE (style) 无cls
            tok = tok + self.pos_s
        
        t_emb = sinusoidal_embedding(t, self.dim)
        t_emb = self.t_mlp(t_emb).unsqueeze(1)  # [B, 1, D]
        d_emb = self.d_embed(torch.full((B,), domain_id, device=x.device)).unsqueeze(1)
        
        return tok + t_emb + d_emb
    
    def forward(self, x_mihc_noisy, x_he_ref, t, return_features=False):
        x_mihc_noisy = torch.clamp(x_mihc_noisy, -1.0, 1.0)
        if self.use_mihc_condition:
            x_he_ref = torch.clamp(x_he_ref, -1.0, 1.0)
        
        # HE流
        if self.use_mihc_condition:
            s = self._tok(x_he_ref, t, domain_id=1, for_style=True)  # [B, 1024, D]
            ref_features_list = []
            style_vec = torch.zeros(x_mihc_noisy.size(0), self.dim, device=x_mihc_noisy.device)
            
            for i, blk in enumerate(self.blocks_s):
                s = blk(s, style_vec)
                if i in [self.depth//4, self.depth//2, 3*self.depth//4]:
                    ref_features_list.append(s)
                
                style_vec = self.style_pool(s.mean(dim=1))
            
            style_vec = torch.nan_to_num(style_vec, nan=0.0)
        else:
            s = None
            style_vec = torch.zeros(x_mihc_noisy.size(0), self.dim, device=x_mihc_noisy.device)
            ref_features_list = []
        
        # mIHC流
        c = self._tok(x_mihc_noisy, t, domain_id=0, for_style=False)  # [B, 1025, D]
        mid_feats = []
        
        time_emb = sinusoidal_embedding(t, self.dim)
        time_emb = self.t_mlp(time_emb)
        dynamic_weights = self.dynamic_weights(c[:, 1:], time_emb, s)  # 忽略cls
        
        for i, blk in enumerate(self.blocks_c):
            if isinstance(blk, CrossDomainBlock) and s is not None:
                c, s = blk(c, s)
                weight = dynamic_weights['cross']
                c = c * weight + (1 - weight) * c
            else:
                c = blk(c, style_vec)
                weight = dynamic_weights['ada']
                c = c * weight + (1 - weight) * c
            
            c = torch.nan_to_num(c, nan=0.0)
            
            if len(ref_features_list) > 0 and i in [self.depth//3, 2*self.depth//3]:
                c[:, 1:] = self.multiscale_fusion(c[:, 1:], ref_features_list)  # 忽略cls
            
            if return_features and i >= self.depth // 2:
                mid_feats.append(c[:, 1:])
        
        c = torch.clamp(c, -10.0, 10.0)
        
        # 反Patchify + decoder（忽略cls）
        B = x_mihc_noisy.size(0)
        h = w = int(math.sqrt(self.num_patches))
        c_patches = rearrange(c[:, 1:], 'b (h w) c -> b c h w', h=h, w=w)  # [B, D, h, w]
        pred = self.decoder(c_patches)  # [B, 3, H, W]
        
        pred = torch.clamp(pred, -1.0, 1.0)
        
        if return_features:
            return pred, mid_feats, style_vec
        else:
            return pred

# 旧的Block类（保持向后兼容）
class Block(nn.Module):
    def __init__(self, dim, heads=8, cross=False):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim, eps=1e-6)
        self.sa = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.cross = cross
        if cross:
            self.ln_cross = nn.LayerNorm(dim, eps=1e-6)
            self.ca = nn.MultiheadAttention(dim, heads, batch_first=True)
        self.ln2 = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = MLP(dim)
        
        # 稳定性参数
        self.gamma_cross = nn.Parameter(torch.ones(1) * 0.1)
        
    def forward(self, q, kv=None):
        x = q
        h, _ = self.sa(self.ln1(x), self.ln1(x), self.ln1(x))
        x = x + h
        
        if self.cross and kv is not None:
            h, _ = self.ca(self.ln_cross(x), self.ln_cross(kv), self.ln_cross(kv))
            x = x + h * self.gamma_cross  # 控制跨域影响
        
        x = x + self.mlp(self.ln2(x))
        return x