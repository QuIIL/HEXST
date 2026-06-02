import os

import argparse
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataloader.ST_dataset import STExternalDataset
from model.HEXST import HEXST
from utils.utils import set_seed


@torch.no_grad()
def eval_epoch(args, model, loader, device):
    model.eval()
    for batch_idx, (slide_ids, coords, feats_img, gg) in tqdm(enumerate(loader)):
        feats_img = feats_img.to(device)
        feats_img = feats_img[0] if feats_img.ndim == 3 else feats_img
        coords = np.array(coords)
        coords = coords[0] if coords.ndim == 3 else coords
        outputs = model(feats_img, coords)
        torch.save(outputs["preds"].detach().cpu(), os.path.join(args.save_dir, "{}.pt".format(slide_ids[0])))



def main(args):
    set_seed(args.seed)
    os.makedirs(args.save_dir, exist_ok=True)

    test_ds = STExternalDataset(args.base_dir, args.annotation_path, save_dir=args.save_dir)
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = HEXST(
        input_dim=args.img_dim,
        feat_dim=args.feat_dim,
        hidden_dim=args.hidden_dim,
        num_genes=args.num_genes,
        dropout=args.dropout,
    ).to(device)

    model.load_state_dict(torch.load(args.weights))
    eval_epoch(args, model, test_loader, device)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_dir", type=str, default="/data/TCGA-PRAD-prostate_features/20x_256px_0px_overlap/features_uni_v1")
    parser.add_argument("--annotation_path", type=str, default="/data/TCGA-PRAD-prostate_features/annotation/TCGA-PRAD_gleason_pattern.h5")
    parser.add_argument("--save_dir", type=str, default="/data/TCGA-PRAD-prostate_pred/HEXST")
    parser.add_argument("--weights", type=str, default="./results/erickson_human_prostate_cancer_p1/HEXST_MSEPL_DIOR_IF/model_best.pth")
    parser.add_argument("--img_dim", type=int, default=1024)
    parser.add_argument("--feat_dim", type=int, default=3072)
    parser.add_argument("--hidden_dim", type=int, default=512)
    parser.add_argument("--num_genes", type=int, default=128)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=506)
    args = parser.parse_args()

    main(args)
