import os
from concurrent.futures import ThreadPoolExecutor

import h5py
import numpy as np
import torch
from tqdm import tqdm

from model.HEXSTSimple import HEXST
from model.hex import build_hex_windows_full

ROOT_UNI_PT = "/data/SpaRED/patch_features_uni_256/pt_files"
ROOT_PATCH_IMG = "/data/SpaRED/patches"
ROOT_CSV = "/data/SpaRED/csv"
ROOT_COORDS = "/data/SpaRED/coords"

OUT_DIR = "/data/SpaRED_cache"


def _safe_load_entry(entry):
    file_path, annotation = entry
    try:
        arr = torch.load(file_path, map_location="cpu")
        return arr, annotation
    except Exception as e:
        print(f"[WARN] Failed to load {file_path}: {e}")
        return None, annotation


def preload_uni_feats(feature_dir, img_dir, anno_csv_path, coords_csv_path, split, num_workers=32):
    annotation = {}
    num_genes = None

    with open(anno_csv_path, "r") as rf:
        rf.readline()
        for line in rf:
            sid, slide, sp_split, *gene = line.strip().split(",")
            gene = list(map(float, gene))
            if num_genes is None:
                num_genes = len(gene)
            annotation[sid] = [sp_split, slide, gene]

    with open(coords_csv_path, "r") as rf:
        rf.readline()
        for line in rf:
            sid, x, y = line.strip().split(",")
            if sid in annotation:
                annotation[sid].append([int(x), int(y)])

    data = []
    for path, _, files in os.walk(feature_dir):
        for fname in files:
            if not fname.endswith(".pt"):
                continue
            sid = fname.replace(".pt", "")
            if sid not in annotation:
                continue

            sp_split, slide, gene, coords = annotation[sid]
            if sp_split != split:
                continue

            fpath = os.path.join(path, fname)
            img_path = fpath.replace(feature_dir, img_dir).replace(".pt", ".png")
            data.append((fpath, [img_path, sid, sp_split, slide, gene, coords]))

    feats, meta = [], []
    print(f"[UNI] {split} | N={len(data)}")

    with ThreadPoolExecutor(max_workers=num_workers) as ex:
        for f, m in tqdm(ex.map(_safe_load_entry, data), total=len(data)):
            if f is not None:
                feats.append(f)
                meta.append(m)

    return torch.stack(feats), meta, num_genes


# =========================================================
# scFoundation Merge (Vectorized)
# =========================================================

def merge_scfoundation(project, preload_feats, preload_meta):
    h5_path = f"/data1/SpaRED/embeddings_scFoundation_test/{project}_patch_gene_info_01B-resolution_bulk_cell_embedding_t4_resolution.h5"

    with h5py.File(h5_path, "r") as f:
        emb = f["embedding"][:]  # [M,G]
        uids = np.array([u.decode() for u in f["unique_id"][:]])

    uid_to_idx = {u: i for i, u in enumerate(uids)}

    keep = []
    idxs = []

    for i in range(len(preload_meta)):
        uid = preload_meta[i][1]
        if uid in uid_to_idx:
            j = uid_to_idx[uid]
            if not np.allclose(emb[j], 0):
                keep.append(True)
                idxs.append(j)
                continue
        keep.append(False)

    keep = np.array(keep)
    idxs = np.array(idxs)

    uni_new = preload_feats[keep]
    gene_new = torch.tensor(emb[idxs], dtype=torch.float32)
    meta_new = [m for m, k in zip(preload_meta, keep) if k]

    return uni_new, gene_new, meta_new



def _hex_worker(cpu_feats, coords, stage, shift):
    _, win_masks, win_map, centers, full_slots = \
        build_hex_windows_full(cpu_feats, coords, stage.step_k, shift)

    return shift, {
        "win_map": win_map,
        "win_masks": win_masks,
        "centers": centers,
        "full_slots": full_slots,
    }


def precompute_hex_cache(model_cpu, feats_img_cpu, metadata, num_workers=3):
    coords = np.array([m[-1] for m in metadata])

    hex_cache = {}
    for sid, stage in enumerate([model_cpu.stage1, model_cpu.stage2, model_cpu.stage3], start=1):
        stage_hex = {}

        jobs = [(feats_img_cpu, coords, stage, s) for s in [0, 1, 2]]

        with ThreadPoolExecutor(max_workers=num_workers) as ex:
            for shift, out in ex.map(lambda x: _hex_worker(*x), jobs):
                stage_hex[f"shift{shift}"] = out

        hex_cache[f"stage{sid}"] = stage_hex

    return hex_cache


if __name__ == "__main__":
    os.makedirs(OUT_DIR, exist_ok=True)

    model_cpu = HEXST(input_dim=1024, num_genes=1000).cpu().eval()

    splits = ["train", "val", "test"]

    for project in os.listdir(ROOT_UNI_PT):
        h5_path = f"/data1/SpaRED/embeddings_scFoundation_test/{project}_patch_gene_info_01B-resolution_bulk_cell_embedding_t4_resolution.h5"
        if not os.path.isfile(h5_path):
            continue

        print(f"\n[PROJECT] {project}")

        proj_cache = {}
        num_genes_global = None

        for split in splits:
            feats_uni, meta, num_genes = preload_uni_feats(
                f"{ROOT_UNI_PT}/{project}",
                f"{ROOT_PATCH_IMG}/{project}",
                f"{ROOT_CSV}/{project}_patch_gene_info.csv",
                f"{ROOT_COORDS}/{project}.csv",
                split,
                num_workers=64
            )

            feats_uni, feats_gene, meta = merge_scfoundation(project, feats_uni, meta)

            if num_genes_global is None:
                num_genes_global = num_genes

            hex_cache = precompute_hex_cache(model_cpu, feats_uni, meta)

            proj_cache[split] = {
                "UNI_feats": feats_uni,
                "scFM_feats": feats_gene,
                "metadata": meta,
                "hex": hex_cache,
            }

            print(f"[OK] {project} {split} | N={feats_uni.shape[0]}")

        proj_cache["num_genes"] = num_genes_global

        save_path = f"{OUT_DIR}/{project}.pt"
        torch.save(proj_cache, save_path)
        print(f"[SAVED] {save_path}")
