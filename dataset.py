import torch
from torch.utils.data import Dataset, DataLoader
import nibabel as nib
import numpy as np
from pathlib import Path
from typing import List, Tuple
import re
import random
import cv2
from scipy.ndimage import gaussian_filter, map_coordinates
from config import cfg


class MRIAugmentation:


    def __init__(self, rotation: int = 15, flip_prob: float = 0.5,
                 brightness_range: tuple = (0.9, 1.1),
                 elastic_alpha: float = 30.0, elastic_sigma: float = 8.0,
                 elastic_prob: float = 0.4):
        self.rotation = rotation
        self.flip_prob = flip_prob
        self.brightness_range = brightness_range
        self.elastic_alpha = elastic_alpha
        self.elastic_sigma = elastic_sigma
        self.elastic_prob = elastic_prob

    def __call__(self, image: torch.Tensor, label: torch.Tensor
                 ) -> Tuple[torch.Tensor, torch.Tensor]:
        img_np = image.numpy()
        lbl_np = label.numpy()

        if random.random() < self.flip_prob:
            img_np = np.flip(img_np, axis=-1).copy()
            lbl_np = np.flip(lbl_np, axis=-1).copy()

        angle = random.uniform(-self.rotation, self.rotation)
        if abs(angle) > 0.5:
            h, w = img_np.shape[1], img_np.shape[2]
            M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
            for c in range(img_np.shape[0]):
                img_np[c] = cv2.warpAffine(img_np[c], M, (w, h),
                                           flags=cv2.INTER_LINEAR)
            for c in range(lbl_np.shape[0]):
                lbl_np[c] = cv2.warpAffine(lbl_np[c], M, (w, h),
                                           flags=cv2.INTER_NEAREST)

        if random.random() < self.elastic_prob:
            img_np, lbl_np = self._elastic_deform(img_np, lbl_np)

        factor = random.uniform(*self.brightness_range)
        img_np[:3] = img_np[:3] * factor

        return torch.from_numpy(img_np.copy()), torch.from_numpy(lbl_np.copy())

    def _elastic_deform(self, image, label):
        _, h, w = image.shape
        dx = gaussian_filter(np.random.randn(h, w), self.elastic_sigma) * self.elastic_alpha
        dy = gaussian_filter(np.random.randn(h, w), self.elastic_sigma) * self.elastic_alpha
        y, x = np.meshgrid(np.arange(h), np.arange(w), indexing='ij')
        indices = (y + dy, x + dx)

        deformed_img = np.zeros_like(image)
        for c in range(image.shape[0]):
            deformed_img[c] = map_coordinates(image[c], indices, order=1, mode='constant', cval=0.0)

        deformed_lbl = np.zeros_like(label)
        for c in range(label.shape[0]):
            deformed_lbl[c] = map_coordinates(label[c], indices, order=0, mode='constant', cval=0.0)

        return deformed_img, deformed_lbl


class CMRDataset(Dataset):


    def __init__(self,
                 data_root: Path = Path("Dataset/Train_pre"),
                 sequences: List[str] = None,
                 label_name: str = "Label",
                 transform: callable = None,
                 normalize: bool = False,
                 check_integrity: bool = True,
                 image_size: tuple = (256, 256),
                 include_labels: bool = True,
                 renormalize_t2: bool = True,
                 label_mode: str = 'full',
                 mask_root: str = None,
                 training: bool = False,
                 use_roi_crop: bool = False):
        super().__init__()

        self.data_root = data_root
        self.sequences = sequences or ["C0", "LGE", "T2"]
        self.label_name = label_name
        self.transform = transform
        self.training = training
        self.normalize = normalize
        self.image_size = image_size
        self.include_labels = include_labels
        self.renormalize_t2 = renormalize_t2
        self.label_mode = label_mode
        self.mask_root = Path(mask_root) if mask_root else None
        self.use_roi_crop = use_roi_crop
        self._mask_cache = {}
        self._image_cache = {}
        self.samples = []

        if label_mode == 'myo':
            self.num_label_ch = 1
        elif label_mode == 'pathology_only':
            self.num_label_ch = 2
        else:
            self.num_label_ch = 3

        self._collect_samples(check_integrity)

        if self.mask_root is not None:
            self._preload_masks()

        self._preload_images()

        if len(self.samples) == 0:
            raise RuntimeError("No valid samples found")

    def _collect_samples(self, check_integrity: bool):
        pattern = re.compile(r"_z(\d{3})\.nii\.gz$")

        for data_root in [self.data_root]:
            dirs_to_load = self.sequences.copy()
            if self.include_labels:
                dirs_to_load.append(self.label_name)

            for case_dir in sorted(data_root.glob("Case_*")):
                if not case_dir.is_dir():
                    continue

                seq_files = {}
                for seq in dirs_to_load:
                    seq_dir = case_dir / (seq if seq != "Label" else "Label")
                    if not seq_dir.exists():
                        if check_integrity and self.include_labels:
                            raise FileNotFoundError(f"Missing dir: {seq_dir}")
                        continue

                    files = sorted(seq_dir.glob("*.nii.gz"),
                                   key=lambda x: int(pattern.search(x.name).group(1)))
                    seq_files[seq] = {self._get_z_index(f.name): f for f in files}

                common_z_indices = self._get_common_z_indices(seq_files)
                if not common_z_indices:
                    continue

                case_id = case_dir.name
                for z in common_z_indices:
                    sample = {
                        "case_id": case_id,
                        "z_index": z,
                        "image_paths": [seq_files[seq][z] for seq in self.sequences],
                        "label_path": seq_files.get(self.label_name, {}).get(z),
                        "case_dir": case_dir,
                    }
                    self.samples.append(sample)

    def _get_z_index(self, filename: str) -> int:
        match = re.search(r"_z(\d{3})\.nii\.gz$", filename)
        if not match:
            raise ValueError(f"Invalid filename format: {filename}")
        return int(match.group(1))

    def _get_common_z_indices(self, seq_files: dict) -> List[int]:
        all_z = [set(d.keys()) for d in seq_files.values()]
        common_z = set.intersection(*all_z)
        return sorted(common_z)

    def _preload_images(self):
        for idx, sample in enumerate(self.samples):
            channels = []
            for i, img_path in enumerate(sample["image_paths"]):
                img = self._load_nii(img_path, normalize=self.normalize)
                if i == 2 and self.renormalize_t2:
                    eps = 1e-8
                    img = (img - img.min()) / (img.max() - img.min() + eps)
                channels.append(img)
            self._image_cache[idx] = np.stack(channels, axis=0).astype(np.float32)

    def _preload_masks(self):

        for idx, sample in enumerate(self.samples):
            mask_path = self.mask_root / sample["case_id"] / \
                        f"{sample['case_id']}_z{sample['z_index']:03d}.nii.gz"
            if mask_path.exists():
                prob = self._load_nii(mask_path, normalize=False)
                self._mask_cache[idx] = np.clip(prob.astype(np.float32), 0.0, 1.0)
            else:
                self._mask_cache[idx] = None

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        sample = self.samples[idx]

        image = self._image_cache[idx].copy()


        if sample["label_path"] is not None and self.include_labels:
            raw_label = self._load_nii(sample["label_path"], normalize=False)
            raw_label = raw_label.astype(np.int64)

            valid_vals = [0, 1, 2, 3, 4, 5]
            if not np.all(np.isin(raw_label, valid_vals)):
                invalid_mask = ~np.isin(raw_label, valid_vals)
                print(f"Warning: {sample['case_id']} z={sample['z_index']} "
                      f"invalid label values {np.unique(raw_label[invalid_mask])}")
                raw_label = np.where(np.isin(raw_label, valid_vals), raw_label, 0)

            if self.label_mode == 'myo':
                label = np.isin(raw_label, [1, 2, 3]).astype(np.float32)[np.newaxis, ...]
            elif self.label_mode == 'pathology_only':
                label = np.zeros((2, *raw_label.shape), dtype=np.float32)
                label[0] = (raw_label == 4).astype(np.float32)
                label[1] = (raw_label == 5).astype(np.float32)
            else:
                label = np.zeros((3, *raw_label.shape), dtype=np.float32)
                label[0] = np.isin(raw_label, [1, 2, 3]).astype(np.float32)
                label[1] = (raw_label == 4).astype(np.float32)
                label[2] = (raw_label == 5).astype(np.float32)
        else:
            raw_label = None
            label = np.zeros((self.num_label_ch, *image.shape[1:]), dtype=np.float32)


        if self.mask_root is not None and self.use_roi_crop:
            cached = self._mask_cache.get(idx)
            if cached is not None:
                prob = cached.copy()
                if prob.shape != image.shape[1:]:
                    prob = cv2.resize(prob, image.shape[1:][::-1],
                                     interpolation=cv2.INTER_LINEAR)
                crop_img, crop_lbl = self._roi_crop(image, label, prob)
                if crop_img is not None:
                    image = crop_img
                    label = crop_lbl


        if image.shape[1:] != self.image_size:
            resized_img = np.zeros((image.shape[0], *self.image_size), dtype=np.float32)
            for c in range(image.shape[0]):
                resized_img[c] = cv2.resize(
                    image[c], self.image_size[::-1], interpolation=cv2.INTER_AREA)
            image = resized_img

            resized_lbl = np.zeros((label.shape[0], *self.image_size), dtype=np.float32)
            for c in range(label.shape[0]):
                resized_lbl[c] = cv2.resize(
                    label[c], self.image_size[::-1], interpolation=cv2.INTER_NEAREST)
            label = resized_lbl

        image_tensor = torch.from_numpy(image).float()
        label_tensor = torch.from_numpy(label).float()

        if self.transform:
            image_tensor, label_tensor = self.transform(image_tensor, label_tensor)

        return image_tensor, label_tensor

    def _roi_crop(self, image_3ch, label_2ch, myo_prob):


        H, W = myo_prob.shape
        myo_mask = myo_prob > 0.5
        rows = np.any(myo_mask, axis=1)
        cols = np.any(myo_mask, axis=0)
        if not rows.any() or not cols.any():
            return None, None

        rmin, rmax = int(np.where(rows)[0][0]), int(np.where(rows)[0][-1])
        cmin, cmax = int(np.where(cols)[0][0]), int(np.where(cols)[0][-1])

        cy = (rmin + rmax) / 2.0
        cx = (cmin + cmax) / 2.0
        bh = rmax - rmin + 1
        bw = cmax - cmin + 1

        eh = int(bh * cfg.roi_expand_factor) + 2 * cfg.roi_dilate_px
        ew = int(bw * cfg.roi_expand_factor) + 2 * cfg.roi_dilate_px

        r1 = max(0, int(cy - eh / 2))
        c1 = max(0, int(cx - ew / 2))
        r2 = min(H, r1 + eh)
        c2 = min(W, c1 + ew)

        crop_img = image_3ch[:, r1:r2, c1:c2]
        crop_lbl = label_2ch[:, r1:r2, c1:c2]

        cs = cfg.roi_crop_size
        resized_img = np.zeros((3, *cs), dtype=np.float32)
        for c in range(3):
            resized_img[c] = cv2.resize(crop_img[c], cs[::-1], interpolation=cv2.INTER_LINEAR)
        resized_lbl = np.zeros((2, *cs), dtype=np.float32)
        for c in range(2):
            resized_lbl[c] = cv2.resize(crop_lbl[c], cs[::-1], interpolation=cv2.INTER_NEAREST)

        return resized_img, resized_lbl

    def _load_nii(self, path: Path, normalize: bool) -> np.ndarray:
        try:
            img = nib.load(path).get_fdata().squeeze()
        except Exception:
            raise RuntimeError(f"Cannot load: {path}")

        if img.ndim != 2:
            raise ValueError(f"Not 2D: {path.name}")

        if normalize:
            eps = 1e-6
            img = (img - img.min()) / (img.max() - img.min() + eps)

        return img

    def get_case_ids(self) -> List[str]:
        return sorted({s["case_id"] for s in self.samples})

    def get_case_id(self, idx: int) -> str:
        return self.samples[idx]["case_id"]


class SubsetCMR(Dataset):


    def __init__(self, full_dataset: CMRDataset, case_ids: List[str],
                 transform: callable = None):
        self.full_dataset = full_dataset
        self.indices = [i for i, s in enumerate(full_dataset.samples)
                        if s["case_id"] in case_ids]
        self.transform = transform

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, idx):
        image, label = self.full_dataset[self.indices[idx]]
        if self.transform:
            image, label = self.transform(image, label)
        return image, label


if __name__ == "__main__":
    from config import cfg

    ds1 = CMRDataset(data_root=cfg.data_root, image_size=cfg.image_size,
                     label_mode='myo')
    print(f"Stage1: {len(ds1)} slices, {len(ds1.get_case_ids())} cases")
    img, lbl = ds1[0]
    print(f"  Image: {img.shape}, Label: {lbl.shape}")

    ds2 = CMRDataset(data_root=cfg.data_root, image_size=cfg.image_size,
                     label_mode='pathology_only', mask_root='nonexistent')
    print(f"Stage2: {len(ds2)} slices")
    img2, lbl2 = ds2[0]
    print(f"  Image: {img2.shape}, Label: {lbl2.shape}")
