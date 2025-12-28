# /data/lpc/virtual_staining/HEIHCDIT/train_pix2pix.py
import os, argparse, torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torchvision.utils import save_image
from tqdm import tqdm
from torch.utils.data import DataLoader

from data_hemit import make_hemit_loaders, HEMITDataset
from metrics_hemit import compute_metrics

class DoubleConv(nn.Module):
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class UNet(nn.Module):
    def __init__(self, n_class=3):
        super().__init__()
        self.dconv_down1 = DoubleConv(3, 64)
        self.dconv_down2 = DoubleConv(64, 128)
        self.dconv_down3 = DoubleConv(128, 256)
        self.dconv_down4 = DoubleConv(256, 512)

        self.maxpool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

        self.dconv_up3 = DoubleConv(256 + 512, 256)
        self.dconv_up2 = DoubleConv(128 + 256, 128)
        self.dconv_up1 = DoubleConv(128 + 64, 64)

        self.conv_last = nn.Conv2d(64, n_class, 1)

    def forward(self, x):
        conv1 = self.dconv_down1(x)
        x = self.maxpool(conv1)

        conv2 = self.dconv_down2(x)
        x = self.maxpool(conv2)

        conv3 = self.dconv_down3(x)
        x = self.maxpool(conv3)

        x = self.dconv_down4(x)

        x = self.upsample(x)
        x = torch.cat([x, conv3], dim=1)

        x = self.dconv_up3(x)
        x = self.upsample(x)
        x = torch.cat([x, conv2], dim=1)

        x = self.dconv_up2(x)
        x = self.upsample(x)
        x = torch.cat([x, conv1], dim=1)

        x = self.dconv_up1(x)
        out = self.conv_last(x)

        return out

class PatchGAN(nn.Module):
    def __init__(self, in_channels=3):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels*2, 64, 4, stride=2, padding=1)
        self.conv2 = nn.Conv2d(64, 128, 4, stride=2, padding=1)
        self.bn2 = nn.BatchNorm2d(128)
        self.conv3 = nn.Conv2d(128, 256, 4, stride=2, padding=1)
        self.bn3 = nn.BatchNorm2d(256)
        self.conv4 = nn.Conv2d(256, 512, 4, stride=1, padding=1)
        self.bn4 = nn.BatchNorm2d(512)
        self.conv5 = nn.Conv2d(512, 1, 4, stride=1, padding=1)

    def forward(self, x, y):
        input = torch.cat([x, y], 1)
        x = F.leaky_relu(self.conv1(input), 0.2)
        x = F.leaky_relu(self.bn2(self.conv2(x)), 0.2)
        x = F.leaky_relu(self.bn3(self.conv3(x)), 0.2)
        x = F.leaky_relu(self.bn4(self.conv4(x)), 0.2)
        x = torch.sigmoid(self.conv5(x))
        return x

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader, _ = make_hemit_loaders(args.data_root, args.image_size, args.batch_size, args.num_workers)

    # 新增：加载recon数据集
    recon_ds = HEMITDataset(args.recon_root, args.image_size, train=False, split='recon')
    recon_loader = DataLoader(recon_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    print(f"✓ 加载recon集: {len(recon_ds)} samples")

    gen = UNet().to(device)
    disc = PatchGAN().to(device)
    opt_gen = optim.Adam(gen.parameters(), lr=args.lr, betas=(0.5, 0.999))
    opt_disc = optim.Adam(disc.parameters(), lr=args.lr, betas=(0.5, 0.999))
    criterion_gan = nn.BCELoss()
    criterion_l1 = nn.L1Loss()
    lambda_l1 = 100

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, 'samples'), exist_ok=True)

    step = 0
    for epoch in range(args.epochs):
        gen.train()
        disc.train()
        epoch_loss_g = 0
        epoch_loss_d = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            he = batch['he'].to(device)
            mihc_gt = batch['mihc'].to(device)

            # Train Disc
            pred_mihc = gen(he)
            d_real = disc(he, mihc_gt)
            loss_d_real = criterion_gan(d_real, torch.ones_like(d_real))
            d_fake = disc(he, pred_mihc.detach())
            loss_d_fake = criterion_gan(d_fake, torch.zeros_like(d_fake))
            loss_d = (loss_d_real + loss_d_fake) / 2
            opt_disc.zero_grad()
            loss_d.backward()
            opt_disc.step()
            epoch_loss_d += loss_d.item()

            # Train Gen
            d_fake = disc(he, pred_mihc)
            loss_g_gan = criterion_gan(d_fake, torch.ones_like(d_fake))
            loss_g_l1 = criterion_l1(pred_mihc, mihc_gt) * lambda_l1
            loss_g = loss_g_gan + loss_g_l1
            opt_gen.zero_grad()
            loss_g.backward()
            opt_gen.step()
            epoch_loss_g += loss_g.item()

            if step % args.sample_every == 0:
                with torch.no_grad():
                    grid = torch.cat([he[:4], pred_mihc[:4].clamp(0,1), mihc_gt[:4]], dim=0)
                    save_image(grid, os.path.join(args.out_dir, 'samples', f"train_step{step:06d}.png"), nrow=4)

            step += 1

        print(f"Epoch {epoch+1} G Loss: {epoch_loss_g / len(train_loader):.4f}, D Loss: {epoch_loss_d / len(train_loader):.4f}")

        # 新增：每epoch重建recon数据集
        gen.eval()
        with torch.no_grad():
            for recon_batch in recon_loader:
                he_recon = recon_batch['he'].to(device)
                mihc_gt_recon = recon_batch['mihc'].to(device)
                pred_recon = gen(he_recon)
                grid_recon = torch.cat([he_recon, pred_recon.clamp(0, 1), mihc_gt_recon], dim=0)
                save_image(grid_recon, os.path.join(args.out_dir, 'samples', f"recon_epoch{epoch+1:03d}.png"), nrow=8)
                print(f"✓ 重建recon数据集并保存: recon_epoch{epoch+1:03d}.png")
        gen.train()

    # Evaluation
    gen.eval()
    all_preds, all_gts = [], []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            he = batch['he'].to(device)
            mihc_gt = batch['mihc'].to(device)
            pred = gen(he)
            all_preds.append(pred.cpu())
            all_gts.append(mihc_gt.cpu())

    all_preds = torch.cat(all_preds)
    all_gts = torch.cat(all_gts)
    metrics = compute_metrics(all_preds, all_gts)
    print(metrics)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--recon_root', type=str, default='/data/lpc/virtual_staining/HEIHCDIT/data/HEMIT')
    parser.add_argument('--image_size', type=int, default=512)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--out_dir', type=str, default='runs_pix2pix')
    parser.add_argument('--sample_every', type=int, default=100)
    args = parser.parse_args()
    main(args)