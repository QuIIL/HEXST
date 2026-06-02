import os
from collections import defaultdict

import h5py
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms


def get_train_transform(img_size, mean, std):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(),
        transforms.RandomVerticalFlip(),
        transforms.RandomApply([transforms.RandomRotation((90, 90))]),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.05),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


def get_val_transform(img_size, mean, std):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean, std),
    ])


class STCacheDataset(Dataset):
    def __init__(
            self, cache_path, split="train", mode="slide",
            return_img=False, return_uni=True, return_scfm=True, return_gene_exp=True, return_coords=True, return_hex=True,
            img_size=224, mean=[0.75, 0.55, 0.68], std=[0.25, 0.29, 0.23], transform=None
    ):
        super().__init__()

        self.cache = torch.load(cache_path, map_location="cpu", weights_only=False)

        self.split = split
        self.mode = mode

        data = self.cache[split]

        if return_uni:
            self.feats_uni = data["UNI_feats"]
        if return_scfm:
            self.feats_gene = data["scFM_feats"]

        self.metadata = data["metadata"]
        self.hex_cache = data.get("hex", None)
        self.num_genes = self.cache["num_genes"]

        self.return_img = return_img
        self.return_uni = return_uni
        self.return_scfm = return_scfm
        self.return_gene_exp = return_gene_exp
        self.return_coords = return_coords
        self.return_hex = return_hex

        self.img_size = img_size
        self.mean = mean
        self.std = std

        if return_img:
            if transform is None:
                tf_func = get_train_transform if split == "train" else get_val_transform
                self.transform = tf_func(img_size, mean, std)
            else:
                self.transform = transform

        self.slide_to_indices = defaultdict(list)
        for idx, meta in enumerate(self.metadata):
            slide = meta[3]
            self.slide_to_indices[slide].append(idx)

        self.slides = list(self.slide_to_indices.keys())

    def __len__(self):
        if self.mode == "spot":
            return len(self.metadata)
        else:
            return len(self.slides)

    def __getitem__(self, index):
        if self.mode == "spot":
            return self._get_spot(index)
        else:
            return self._get_slide(index)

    def _get_spot(self, index):
        img_path, spot_id, split, slide, gene_exp, coords = self.metadata[index]

        output = {}
        if self.return_img:
            img = Image.open(img_path).convert("RGB")
            img = self.transform(img)
            output["img"] = img
        if self.return_uni:
            output["feats_img"] = self.feats_uni[index]
        if self.return_scfm:
            output["feats_gene"] = self.feats_gene[index]
        if self.return_gene_exp:
            output["gene_exp"] = torch.tensor(gene_exp, dtype=torch.float32)
        if self.return_coords:
            output["coords"] = torch.tensor(coords, dtype=torch.float32)

        return output

    def _get_slide(self, index):
        slide_id = self.slides[index]
        indices = self.slide_to_indices[slide_id]

        feats_uni = self.feats_uni[indices]
        feats_gene = self.feats_gene[indices]

        coords = [self.metadata[i][-1] for i in indices]
        gene_exp = torch.tensor([self.metadata[i][4] for i in indices], dtype=torch.float32)

        output = {
            "slide": slide_id,
            "feats_img": feats_uni,
            "feats_gene": feats_gene,
            "gene_exp": gene_exp,
            "coords": coords
        }

        if self.return_hex:
            output["hex"] = self.hex_cache

        return output

class STExternalDataset(Dataset):
    def __init__(self, base_dir, annotation_path, save_dir=None):
        super().__init__()

        self.data = []

        feature_paths = []
        for path, dir, files in os.walk(base_dir):
            for filename in files:
                ext = os.path.splitext(filename)[1]
                if ext != ".h5":
                    continue
                slide_id = filename.replace(ext, "")
                if "DX" not in slide_id:
                    continue
                # if save_dir is not None:
                #     save_path = os.path.join(save_dir, "{}.pt".format(slide_id))
                #     if os.path.exists(save_path):
                #         continue

                feature_path = os.path.join(path, filename)
                feature_paths.append([slide_id, feature_path])

        cnt = [0, 0, 0, 0, 0]
        if annotation_path is not None and os.path.exists(annotation_path):
            with h5py.File(annotation_path, "r") as h5:
                for slide_id, feature_path in feature_paths:
                    g = h5["slides"][slide_id]
                    gg = int(g["gleason_grade_group"][()]) - 1
                    p = int(g["primary_gleason"][()])
                    s = int(g["secondary_gleason"][()])
                    self.data.append((slide_id, feature_path, gg))
                    cnt[gg] += 1
        else:
            for slide_id, feature_path in feature_paths:
                # if "TCGA-44-6776-01Z-00-DX1.551e200f-5f40-4b95-8b2f-7c6000a21be0" not in slide_id:
                #     continue
                self.data.append((slide_id, feature_path, 0))

        print("Loaded {} slides ({})".format(len(self.data), cnt))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        slide_id, feature_path, gg = self.data[index]

        with h5py.File(feature_path, "r") as f:
            coords = f["coords"][:]
            features = f["features"][:]

        if slide_id == "TCGA-J4-A67L-01Z-00-DX1.4B2B89CD-B390-488F-AE3F-9E81E6D860AD":
            mask = coords[:, 0] > 81011
            coords = coords[mask]
            features = features[mask]
        if slide_id == "TCGA-J2-8192-01Z-00-DX1.A784F381-7906-480F-99A1-0B88005953A0":
            mask = coords[:, 0] < 95676
            coords = coords[mask]
            features = features[mask]
        if slide_id == "TCGA-49-6744-01Z-00-DX3.fa64d744-6caa-4f62-8689-33da9c312838":
            mask = coords[:, 0] < 86332
            coords = coords[mask]
            features = features[mask]

        return slide_id, coords, features, gg
