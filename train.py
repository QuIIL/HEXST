import os

import argparse
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader

from dataloader.ST_dataset import STCacheDataset
from model.HEXST import HEXST
from utils.config import load_config
from utils.loss import STORLoss
from utils.metric import MetricCalculator
from utils.scheduler import WarmupCosineScheduler
from utils.utils import set_seed, log


def train_epoch(args, model, loader, criterion, optimizer, device):
    model.train()

    loss_sum = 0.0
    all_preds, all_y = [], []

    for batch_idx, batch in enumerate(loader):
        feats_img = batch["feats_img"].to(device)
        feats_gene = batch["feats_gene"].to(device)
        gene_exp = batch["gene_exp"].to(device)
        coords = batch["coords"]
        coords = np.array(coords)[:, :, 0]

        feats_img = feats_img[0] if feats_img.ndim == 3 else feats_img
        feats_gene = feats_gene[0] if feats_gene.ndim == 3 else feats_gene
        gene_exp = gene_exp[0] if gene_exp.ndim == 3 else gene_exp

        outputs = model(feats_img, coords)
        outputs["feats_gene"] = feats_gene
        loss = criterion(gene_exp, outputs)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        all_preds.append(outputs["preds"].detach().cpu())
        all_y.append(gene_exp.detach().cpu())
        loss_sum += float(loss.item()) * gene_exp.shape[0]
        log(args.data.log_path, f"[{batch_idx}]" + criterion.get_loss_log())

    all_preds = torch.cat(all_preds, 0)  # [N_total, G]
    all_y = torch.cat(all_y, 0)  # [N_total, G]

    total_loss = loss_sum / all_preds.shape[0]
    train_metrics = MetricCalculator.get_metrics(all_preds, all_y)

    return total_loss, train_metrics


@torch.no_grad()
def eval_epoch(args, model, loader, criterion, device):
    model.eval()

    loss_sum = 0
    all_preds, all_y = [], []

    for batch_idx, batch in enumerate(loader):
        feats_img = batch["feats_img"].to(device)
        feats_gene = batch["feats_gene"].to(device)
        gene_exp = batch["gene_exp"].to(device)
        coords = batch["coords"]
        coords = np.array(coords)[:, :, 0]

        feats_img = feats_img[0] if feats_img.ndim == 3 else feats_img
        feats_gene = feats_gene[0] if feats_gene.ndim == 3 else feats_gene
        gene_exp = gene_exp[0] if gene_exp.ndim == 3 else gene_exp

        outputs = model(feats_img, coords)
        outputs["feats_gene"] = feats_gene
        loss = criterion(gene_exp, outputs)

        all_preds.append(outputs["preds"].detach().cpu())
        all_y.append(gene_exp.detach().cpu())
        loss_sum += float(loss.item()) * gene_exp.shape[0]
        log(args.data.log_path, f"[EVAL] " + criterion.get_loss_log())

    all_preds = torch.cat(all_preds, 0)  # [N_total, G]
    all_y = torch.cat(all_y, 0)  # [N_total, G]

    total_loss = loss_sum / all_preds.shape[0]
    eval_metrics = MetricCalculator.get_metrics(all_preds, all_y)

    return total_loss, eval_metrics


def main(args):
    set_seed(args.train.seed)
    exp_tag = "{}_{}_{}_{}".format(args.model.name, args.loss.function.name, args.loss.mode.name, args.loss.type.name)
    exp_tag = exp_tag + "_" + args.tag if args.tag is not None and len(args.tag) > 0 else exp_tag
    args.data.base_path = os.path.join(args.data.base_path, args.data.project) + ".pt"
    args.data.save_dir = os.path.join(args.data.save_dir, args.data.project, exp_tag)
    args.data.log_path = os.path.join(args.data.save_dir, 'log.txt')
    os.makedirs(args.data.save_dir, exist_ok=True)
    log(args.data.log_path, str(args))

    train_ds = STCacheDataset(args.data.base_path, split="train")
    val_ds = STCacheDataset(args.data.base_path, split="val")
    test_ds = STCacheDataset(args.data.base_path, split="test")
    train_loader = DataLoader(train_ds, batch_size=1, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)
    args.model.num_genes = train_ds.num_genes if args.model.num_genes is None else args.model.num_genes
    log(args.data.log_path, f"[{args.data.project}] Slides: Train={len(train_ds)} Val={len(val_ds)} Test={len(test_ds)}")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HEXST(
        input_dim=args.model.img_dim,
        feat_dim=args.model.feat_dim,
        hidden_dim=args.model.hidden_dim,
        num_genes=args.model.num_genes,
        dropout=args.model.dropout,
    ).to(device)

    optimizer = optim.Adam(model.parameters(), lr=args.train.lr, weight_decay=args.train.weight_decay)
    scheduler = None
    if args.train.cosine_scheduler:
        scheduler = WarmupCosineScheduler(
            optimizer,
            warmup_epochs=args.train.warmup_epochs,
            max_epochs=args.train.epochs,
            min_lr=args.train.lr / 10,
        )
    criterion = STORLoss(
        args.loss.type.img, args.loss.type.feat,
        args.loss.mode.regression, args.loss.mode.differential,
        args.loss.function.MSE, args.loss.function.PL
    )

    best_loss = 99999999
    last_model_path = os.path.join(args.data.save_dir, "model_last.pth")
    best_model_path = os.path.join(args.data.save_dir, "model_best.pth")
    for epoch in range(1, args.train.epochs + 1):
        train_loss, train_metrics = train_epoch(args, model, train_loader, criterion, optimizer, device)
        val_loss, val_metrics = eval_epoch(args, model, val_loader, criterion, device)

        if scheduler:
            scheduler.step()

        log(args.data.log_path, f"[Epoch {epoch}/{args.train.epochs}] Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f}")
        log(args.data.log_path, "PCC M {:.4f} S {:.4f} F {:.4f}  MI M {:.4f} F {:.4f}\n".format(
            val_metrics["PCC_M"], val_metrics["PCC_S"], val_metrics["PCC_F"], val_metrics["MI_M"], val_metrics["MI_F"]
        ))

        torch.save(model.state_dict(), last_model_path)

        if val_loss < best_loss:
            best_loss = val_loss
            torch.save(model.state_dict(), best_model_path)

    model.load_state_dict(torch.load(best_model_path))
    test_loss, test_metrics = eval_epoch(args, model, test_loader, criterion, device)

    log(args.data.log_path, f"[TEST] Loss={test_loss:.4f}")
    log(args.data.log_path, str(test_metrics))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_config", type=str, default="./config/baseline.yaml")
    parser.add_argument("--data_config", type=str, default=None)
    parser.add_argument("--model_config", type=str, default=None)
    parser.add_argument("--loss_function_config", type=str, default=None)
    parser.add_argument("--loss_mode_config", type=str, default=None)
    parser.add_argument("--loss_type_config", type=str, default=None)

    cfg = parser.parse_args()

    args = load_config([
        cfg.base_config, cfg.data_config, cfg.model_config,
        cfg.loss_function_config, cfg.loss_mode_config, cfg.loss_type_config,
    ])

    main(args)
