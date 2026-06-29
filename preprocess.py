from pathlib import Path
import nibabel as nib
import SimpleITK as sitk
import numpy as np
import re
from typing import Dict, List
import cv2


def preprocess_dataset(
        input_root: Path = Path("Dataset/Train"),
        output_root: Path = Path("Dataset/Train_pre"),
        sequences: List[str] = None,
        label_suffix: str = "gd",
        n4_iterations: int = 100
) -> None:

    if sequences is None:
        sequences = ["C0", "LGE", "T2"]

    output_root.mkdir(parents=True, exist_ok=True)
    case_dirs = [d for d in input_root.glob("Case*") if d.is_dir()]
    print(f"发现{len(case_dirs)}个病例需要处理")

    for case_dir in case_dirs:
        process_single_case(
            case_dir=case_dir,
            output_root=output_root,
            sequences=sequences,
            label_suffix=label_suffix,
            n4_iterations=n4_iterations
        )


def process_single_case(
        case_dir: Path,
        output_root: Path,
        sequences: List[str],
        label_suffix: str,
        n4_iterations: int
) -> None:
    case_id = case_dir.name.replace("Case", "Case_")
    print(f"\n正在处理病例: {case_id}")

    file_map = organize_case_files(case_dir, sequences, label_suffix)

    for seq in sequences:
        if seq not in file_map:
            print(f"警告：缺失{seq}序列文件，跳过处理")
            continue

        process_image_sequence(
            input_path=file_map[seq],
            case_id=case_id,
            seq=seq,
            output_root=output_root,
            n4_iterations=n4_iterations
        )

    if label_suffix in file_map:
        process_label_sequence(
            input_path=file_map[label_suffix],
            case_id=case_id,
            output_root=output_root
        )
    else:
        print(f"警告：缺失标签文件，跳过处理")


def organize_case_files(
        case_dir: Path,
        sequences: List[str],
        label_suffix: str
) -> Dict[str, Path]:
    file_map = {}
    pattern = re.compile(rf"{case_dir.name}_(\w+)\.nii\.gz")

    for file in case_dir.glob("*.nii.gz"):
        if match := pattern.match(file.name):
            suffix = match.group(1)
            if suffix in sequences:
                file_map[suffix] = file
            elif suffix == label_suffix:
                file_map[label_suffix] = file
    return file_map


def process_image_sequence(
        input_path: Path,
        case_id: str,
        seq: str,
        output_root: Path,
        n4_iterations: int
) -> None:
    print(f"处理序列: {seq}...")

    try:
        img_data, affine = load_nii_data(input_path)
        corrected_data = n4_bias_correction_3d(img_data, n4_iterations)
        normalized_data = normalize_volume(corrected_data)

        save_2d_slices(
            data=normalized_data,
            affine=affine,
            case_id=case_id,
            seq=seq,
            output_root=output_root,
            is_label=False
        )
    except Exception as e:
        print(f"处理失败: {seq} - {str(e)}")


def process_label_sequence(
    input_path: Path,
    case_id: str,
    output_root: Path
) -> None:
    print("处理分割标签...")
    try:
        label_data, affine = load_nii_data(input_path)

        valid_vals = {0, 200, 1220, 2221, 600, 500}
        unmapped_mask = np.isin(label_data, list(valid_vals), invert=True)
        if np.any(unmapped_mask):
            unmapped_vals = np.unique(label_data[unmapped_mask])
            print(f"警告: {input_path.name} 包含未映射的标签值: {unmapped_vals}")
            label_data[unmapped_mask] = 0

        mapped_data = np.zeros_like(label_data, dtype=np.uint8)
        mapped_data[label_data == 0] = 0
        mapped_data[label_data == 200] = 1
        mapped_data[label_data == 1220] = 2
        mapped_data[label_data == 2221] = 3
        mapped_data[label_data == 600] = 4
        mapped_data[label_data == 500] = 5

        save_2d_slices(
            data=mapped_data,
            affine=affine,
            case_id=case_id,
            seq="Label",
            output_root=output_root,
            is_label=True
        )
    except Exception as e:
        print(f"标签处理失败: {str(e)}")


def load_nii_data(file_path: Path) -> tuple:
    nii_img = nib.load(file_path)
    data = nii_img.get_fdata()
    affine = nii_img.affine

    if data.ndim != 3:
        raise ValueError(f"无效的3D数据: {file_path.name}")

    return data, affine


def n4_bias_correction_3d(data: np.ndarray, iterations: int) -> np.ndarray:
    sitk_image = sitk.GetImageFromArray(data.astype(np.float32))
    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations([iterations] * 4)
    corrected = corrector.Execute(sitk_image)
    return sitk.GetArrayFromImage(corrected)


def normalize_volume(data: np.ndarray,
                     p_low: float = 0.5,
                     p_high: float = 99.5) -> np.ndarray:


    vmin = np.percentile(data, p_low)
    vmax = np.percentile(data, p_high)
    clipped = np.clip(data, vmin, vmax)

    mean = clipped.mean()
    std = clipped.std()
    if std < 1e-6:
        std = 1.0
    return (clipped - mean) / std


def save_2d_slices(
    data: np.ndarray,
    affine: np.ndarray,
    case_id: str,
    seq: str,
    output_root: Path,
    is_label: bool
) -> None:
    num_slices = data.shape[2]
    print(f"正在保存{num_slices}个二维切片...")

    output_dir = output_root / case_id / seq
    output_dir.mkdir(parents=True, exist_ok=True)

    for z in range(num_slices):
        try:
            slice_2d = data[:, :, z]
            if is_label:
                slice_2d = cv2.resize(slice_2d, (512, 512),
                                       interpolation=cv2.INTER_NEAREST)
            else:
                slice_2d = cv2.resize(slice_2d, (512, 512),
                                       interpolation=cv2.INTER_AREA)

            slice_affine = affine.copy()
            slice_affine[2, 3] = z * affine[2, 2] + affine[2, 3]

            nii_slice = nib.Nifti1Image(slice_2d, slice_affine)
            filename = f"{case_id}_{seq}_z{z:03d}.nii.gz"
            nib.save(nii_slice, output_dir / filename)
        except Exception as e:
            print(f"切片{z}保存失败: {str(e)}")


if __name__ == "__main__":
    import argparse
    from config import cfg

    parser = argparse.ArgumentParser(description="CMR 数据预处理")
    parser.add_argument('--input_root', type=Path, default=cfg.input_root,
                        help='原始数据目录')
    parser.add_argument('--output_root', type=Path, default=cfg.output_root,
                        help='预处理输出目录')
    args = parser.parse_args()

    try:
        preprocess_dataset(
            input_root=args.input_root,
            output_root=args.output_root,
            sequences=cfg.sequences,
            label_suffix=cfg.label_suffix,
            n4_iterations=cfg.n4_iterations
        )
        print("\n预处理完成!")
    except Exception as e:
        print(f"\n处理流程出错: {str(e)}")
