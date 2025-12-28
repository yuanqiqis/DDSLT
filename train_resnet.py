import os, argparse, torch
import torch.nn as nn
import torch.nn.functional as F
from torch import optim
from torchvision import models
from torchvision.utils import save_image
from tqdm import tqdm
from torch.utils.data import DataLoader

from data_hemit import make_hemit_loaders, HEMITDataset
from metrics_hemit import compute_metrics

class ResNetGenerator(nn.Module):
    def __init__(self, in_channels=3, out_channels=3):
        super().__init__()
        resnet = models.resnet50(pretrained=False)
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False),
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2,
            resnet.layer3,
            resnet.layer4
        )
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(2048, 1024, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(1024, 512, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(512, 256, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(256, 128, kernel_size=4, stride=2, padding=1),
            nn.ReLU(),
            nn.ConvTranspose2d(128, out_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()
        )

    def forward(self, x):
        features = self.encoder(x)  # [B, 2048, H/32, W/32]
        out = self.decoder(features)
        return out

def main(args):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_loader, val_loader, _ = make_hemit_loaders(args.data_root, args.image_size, args.batch_size, args.num_workers)

    # 新增：加载recon数据集
    recon_ds = HEMITDataset(args.recon_root, args.image_size, train=False, split='recon')
    recon_loader = DataLoader(recon_ds, batch_size=8, shuffle=False, num_workers=0, pin_memory=True)
    print(f"✓ 加载recon集: {len(recon_ds)} samples")

    model = ResNetGenerator().to(device)
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.L1Loss()

    os.makedirs(args.out_dir, exist_ok=True)
    os.makedirs(os.path.join(args.out_dir, 'samples'), exist_ok=True)

    step = 0
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        for batch in tqdm(train_loader, desc=f"Epoch {epoch+1}/{args.epochs}"):
            he = batch['he'].to(device)
            mihc_gt = batch['mihc'].to(device)
            pred_mihc = model(he)
            loss = criterion(pred_mihc, mihc_gt)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()

            if step % args.sample_every == 0:
                with torch.no_grad():
                    grid = torch.cat([he[:4], pred_mihc[:4].clamp(0,1), mihc_gt[:4]], dim=0)
                    save_image(grid, os.path.join(args.out_dir, 'samples', f"train_step{step:06d}.png"), nrow=4)

            step += 1

        print(f"Epoch {epoch+1} Loss: {epoch_loss / len(train_loader):.4f}")

        # 新增：每epoch重建recon数据集
        model.eval()
        with torch.no_grad():
            for recon_batch in recon_loader:
                he_recon = recon_batch['he'].to(device)
                mihc_gt_recon = recon_batch['mihc'].to(device)
                pred_recon = model(he_recon)
                grid_recon = torch.cat([he_recon, pred_recon.clamp(0, 1), mihc_gt_recon], dim=0)
                save_image(grid_recon, os.path.join(args.out_dir, 'samples', f"recon_epoch{epoch+1:03d}.png"), nrow=8)
                print(f"✓ 重建recon数据集并保存: recon_epoch{epoch+1:03d}.png")
        model.train()

    # Evaluation on val
    model.eval()
    all_preds, all_gts = [], []
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Validation"):
            he = batch['he'].to(device)
            mihc_gt = batch['mihc'].to(device)
            pred = model(he)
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
    parser.add_argument('--out_dir', type=str, default='runs_resnet')
    parser.add_argument('--sample_every', type=int, default=100)
    args = parser.parse_args()
    main(args)