from dataclasses import dataclass
from pathlib import Path


@dataclass
class cfg:


    _shared_data = Path("/your/dataset/path")
    input_root = _shared_data / "Train"
    output_root = _shared_data / "Train_pre"
    data_root = _shared_data / "Train_pre"
    test_data_root = _shared_data / "Test_pre"
    sequences = ["C0", "LGE", "T2"]
    label_suffix = "gd"
    n4_iterations = 100
    num_workers: int = 8
    split_ratio: float = 0.89
    transform: callable = None
    normalize: bool = False
    check_integrity: bool = True
    image_size: tuple = (256, 256)


    base_channels: int = 128
    encoder_depth: int = 4
    dropout: float = 0.25
    use_t2_enhance: bool = True


    stage1_num_classes: int = 1
    stage1_num_anatomy: int = 1
    stage1_num_pathology: int = 0
    stage1_tversky_alphas: tuple = (0.5,)
    stage1_tversky_betas: tuple = (0.5,)
    stage1_pos_weight: float = 1.0


    stage2_in_channels: int = 3
    stage2_num_classes: int = 2
    stage2_num_anatomy: int = 0
    stage2_num_pathology: int = 2
    stage2_tversky_alphas: tuple = (0.2, 0.3)
    stage2_tversky_betas: tuple = (0.8, 0.7)
    stage2_dice_weight: float = 0.15
    stage2_tversky_weight: float = 0.15
    stage2_focal_weight: float = 0.7
    focal_gamma: float = 2.0
    focal_alpha: float = 0.75
    stage2_encoder_lr_ratio: float = 0.1


    use_roi_crop: bool = False
    roi_expand_factor: float = 1.5
    roi_dilate_px: int = 5
    roi_crop_size: tuple = (128, 128)


    mask_root: str = "masks"


    epochs: int = 100
    batch_size: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 3e-4
    clip_grad: bool = True
    max_grad_norm: float = 1.0
    grad_accumulation: int = 2
    k_folds: int = 5


    rotation: int = 25
    flip_prob: float = 0.5
    brightness_range: tuple = (0.9, 1.1)
    elastic_alpha: float = 15.0
    elastic_sigma: float = 8.0
    elastic_prob: float = 0.25
    mask_noise_std: float = 0.05


    dice_smooth: float = 1e-3
    num_anatomy: int = 1
    num_pathology: int = 2
    bce_pos_weight_anatomy: float = 1.0
    bce_pos_weight_pathology: float = 2.5
    tversky_alphas: tuple = (0.5, 0.5, 0.5)
    tversky_betas: tuple = (0.5, 0.5, 0.5)
    dice_weight: float = 0.5
    tversky_weight: float = 0.3
    bce_weight: float = 0.2
    aux_weight: float = 0.3


    early_stopping_patience: int = 30
    min_lr: float = 1e-6
    warmup_epochs: int = 8
    lr_scheduler: str = "cosine"
    ema_decay: float = 0.97


    device: str = "cuda:0"
    log_dir: str = "logs"
    save_dir: str = "checkpoints/plan_c_full"
    save_interval: int = 10
    print_interval: int = 50
    use_amp: bool = False
    seed: int = 42


    resume_training: bool = False
    checkpoint_path: str = ""


    skip_round1: bool = True
    use_round2: bool = False


cfg = cfg()
