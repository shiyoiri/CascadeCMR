import os
import sys
import time
import math
import random
from datetime import datetime
from pathlib import Path
import torch
import numpy as np
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from config import cfg
from dataset import CMRDataset, SubsetCMR, MRIAugmentation
from model import SimpleUNet
from losses import HybridLoss
import torch.nn as nn
import nibabel as nib


class Tee:
    def __init__(self, filepath):
        self.file = open(filepath, 'w', encoding='utf-8')
        self.stdout = sys.stdout

    def write(self, data):
        self.stdout.write(data)
        self.file.write(data)
        self.file.flush()

    def flush(self):
        self.stdout.flush()
        self.file.flush()


def run_training(data_root, save_dir, device, train_aug):


    k = cfg.k_folds

    full_dataset = CMRDataset(data_root=data_root, image_size=cfg.image_size,
                               label_mode='full')
    all_case_ids = full_dataset.get_case_ids()

    print(f"Dataset: {len(full_dataset)} slices, {len(all_case_ids)} cases")
    print(f"{k}-fold CV (2D stratified: burden + myo%)")


    case_burdens = {}
    case_myo_pcts = {}
    for cid in all_case_ids:
        case_indices = [i for i, s in enumerate(full_dataset.samples)
                       if s['case_id'] == cid]
        patho_ratios = []
        myo_pcts = []
        for idx in case_indices:
            _, lbl = full_dataset[idx]
            myo = (lbl[0] > 0.5).sum().item()
            patho = ((lbl[1] > 0.5) | (lbl[2] > 0.5)).sum().item()
            myo_pcts.append(myo / (cfg.image_size[0] * cfg.image_size[1]))
            if myo > 0:
                patho_ratios.append(patho / myo)
        case_burdens[cid] = np.mean(patho_ratios) if patho_ratios else 0.0
        case_myo_pcts[cid] = np.mean(myo_pcts) if myo_pcts else 0.0

    burden_order = sorted(all_case_ids, key=lambda c: case_burdens[c])
    myo_order = sorted(all_case_ids, key=lambda c: case_myo_pcts[c])
    burden_rank = {c: i for i, c in enumerate(burden_order)}
    myo_rank = {c: i for i, c in enumerate(myo_order)}
    combined = {c: burden_rank[c] + myo_rank[c] for c in all_case_ids}

    sorted_cases = sorted(all_case_ids, key=lambda c: combined[c])
    fold_splits = []
    for fold in range(k):
        val_cases = [sorted_cases[i] for i in range(fold, len(sorted_cases), k)]
        train_cases = [c for c in all_case_ids if c not in val_cases]
        fold_splits.append((train_cases, val_cases))
        val_burdens = [case_burdens[c] for c in val_cases]
        val_myos = [case_myo_pcts[c] for c in val_cases]
        print(f"Fold {fold + 1}: burden {np.mean(val_burdens):.4f} "
              f"[{np.min(val_burdens):.4f}-{np.max(val_burdens):.4f}]  "
              f"myo% {np.mean(val_myos)*100:.2f}")

    warmup_epochs = cfg.warmup_epochs
    cosine_epochs = cfg.epochs - warmup_epochs
    eta_ratio = cfg.min_lr / cfg.learning_rate

    def lr_lambda(epoch):
        if epoch < warmup_epochs:
            return 1.0
        progress = (epoch - warmup_epochs) / max(cosine_epochs, 1)
        return eta_ratio + 0.5 * (1 + math.cos(math.pi * progress)) * (1 - eta_ratio)


    print(f"\n{'='*60}")
    print(f"Stage 1: 1-ch Myocardium UNet (C0+LGE+T2 -> myocardium)")
    print(f"{'='*60}")

    stage1_results = []

    for fold in range(k):
        train_cases, val_cases = fold_splits[fold]
        print(f"\n--- Stage1 Fold {fold + 1}/{k} ---")
        print(f"Train cases: {len(train_cases)} | Val cases: {len(val_cases)}")

        best_path = os.path.join(save_dir, f'best_model_stage1_fold{fold}.pth')
        if os.path.exists(best_path):
            ckpt = torch.load(best_path, map_location='cpu', weights_only=False)
            stage1_results.append((ckpt['best_dice'], ckpt.get('epoch', -1),
                                   ckpt.get('per_class_dice', [])))
            print(f"  Skipping (already done, best dice {ckpt['best_dice']:.4f})")
            continue

        train_ds = CMRDataset(data_root=data_root, image_size=cfg.image_size,
                              label_mode='myo')
        val_ds = CMRDataset(data_root=data_root, image_size=cfg.image_size,
                            label_mode='myo')

        train_loader = DataLoader(
            SubsetCMR(train_ds, train_cases, transform=train_aug),
            batch_size=cfg.batch_size, shuffle=True,
            num_workers=cfg.num_workers, pin_memory=True, drop_last=True)
        val_loader = DataLoader(
            SubsetCMR(val_ds, val_cases),
            batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=True)

        model = SimpleUNet(
            in_channels=3, num_classes=cfg.stage1_num_classes,
            base_channels=cfg.base_channels, depth=cfg.encoder_depth,
            dropout=cfg.dropout, use_t2_enhance=cfg.use_t2_enhance).to(device)

        ema_state_dict = {k: v.clone().detach()
                          for k, v in model.state_dict().items()}

        optimizer = torch.optim.AdamW(
            model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        criterion = HybridLoss(
            num_anatomy=cfg.stage1_num_anatomy, num_pathology=cfg.stage1_num_pathology,
            dice_smooth=cfg.dice_smooth, focal_alpha=cfg.focal_alpha,
            focal_gamma=cfg.focal_gamma,
            tversky_alphas=cfg.stage1_tversky_alphas,
            tversky_betas=cfg.stage1_tversky_betas, aux_weight=cfg.aux_weight,
            dice_weight=cfg.dice_weight, tversky_weight=cfg.tversky_weight,
            focal_weight=cfg.bce_weight).to(device)

        scaler = torch.amp.GradScaler('cuda', enabled=cfg.use_amp)
        latest_path = os.path.join(save_dir, f'latest_stage1_fold{fold}.pth')
        start_epoch = 0
        if os.path.exists(latest_path):
            ckpt = torch.load(latest_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model'])
            ema_state_dict = ckpt.get('ema_state_dict',
                {k: v.clone().detach() for k, v in model.state_dict().items()})
            optimizer.load_state_dict(ckpt['optimizer'])
            best_dice = ckpt['best_dice']
            best_epoch = ckpt.get('epoch', 0)
            start_epoch = ckpt.get('epoch', 0) + 1
            for _ in range(start_epoch):
                scheduler.step()
            print(f"  Resumed from latest checkpoint @ epoch {start_epoch}")
        else:
            best_dice = 0.0
        best_epoch = 0 if start_epoch == 0 else best_epoch
        epochs_no_improve = 0

        for epoch in range(start_epoch, cfg.epochs):
            if epoch == 0 or (epoch + 1) % 10 == 0:
                current_lr = optimizer.param_groups[0]['lr']
                print(f"\nEpoch {epoch + 1}/{cfg.epochs}  LR: {current_lr:.2e}")

            start_time = time.time()
            train_loss = train_epoch(model, train_loader, optimizer,
                                     criterion, device, scaler, ema_state_dict)

            orig_state = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state_dict)
            val_loss, val_dice, per_class_dice = validate(
                model, val_loader, criterion, device, cfg.stage1_num_classes)
            model.load_state_dict(orig_state)

            scheduler.step()
            epoch_time = time.time() - start_time

            if val_dice > best_dice:
                best_dice = val_dice
                best_epoch = epoch + 1
                epochs_no_improve = 0
                save_checkpoint({
                    'epoch': epoch, 'model': ema_state_dict,
                    'ema_state_dict': ema_state_dict,
                    'optimizer': optimizer.state_dict(),
                    'best_dice': best_dice, 'per_class_dice': per_class_dice,
                }, filename=os.path.join(save_dir, f'best_model_stage1_fold{fold}.pth'),
                   latest_filename=os.path.join(save_dir, f'latest_stage1_fold{fold}.pth'))
            else:
                epochs_no_improve += 1

            comps = criterion.last_components
            comp_str = " ".join(f"{k}: {v:.3f}" for k, v in comps.items()
                                if k != 'aux_sum')
            labels_str = " ".join(f"{d:.4f}" for d in per_class_dice)
            print(f"Epoch {epoch + 1:3d} | {epoch_time:.1f}s | "
                  f"T: {train_loss:.4f} V: {val_loss:.4f} | Dice {val_dice:.4f}")
            print(f"  PerClass | {labels_str}")
            print(f"  LossComp | {comp_str}")

            if epochs_no_improve >= cfg.early_stopping_patience:
                print(f"Early stop: no improvement for {cfg.early_stopping_patience} epochs")
                break

        stage1_results.append((best_dice, best_epoch, per_class_dice))
        print(f"\nStage1 Fold {fold + 1} done | Best Dice: {best_dice:.4f} @ Epoch {best_epoch}")

        del model, optimizer, ema_state_dict, scaler, criterion
        torch.cuda.empty_cache()


    print(f"\n{'='*60}")
    print(f"Stage 1 CV Summary")
    print(f"{'='*60}")
    s1_dices = [r[0] for r in stage1_results]
    for i, (d, e, _) in enumerate(stage1_results):
        print(f"  Fold {i + 1}: Dice {d:.4f} @ Epoch {e}")
    print(f"  CV Mean Dice: {np.mean(s1_dices):.4f} +/- {np.std(s1_dices):.4f}")


    print(f"\n{'='*60}")
    print(f"Generating S1 soft probability maps (cross-fold prediction)")
    print(f"{'='*60}")

    prob_base = os.path.join(save_dir, cfg.mask_root)
    full_ds_myo = CMRDataset(data_root=data_root, image_size=cfg.image_size,
                              label_mode='myo')

    for fold in range(k):
        fold_prob_dir = os.path.join(prob_base, f'fold{fold}')
        os.makedirs(fold_prob_dir, exist_ok=True)
        print(f"Fold {fold}: loading S1 model, predicting all cases...")

        ckpt_path = os.path.join(save_dir, f'best_model_stage1_fold{fold}.pth')
        checkpoint = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = SimpleUNet(3, cfg.stage1_num_classes, cfg.base_channels,
                           cfg.encoder_depth, cfg.dropout, cfg.use_t2_enhance).to(device)
        model.load_state_dict(checkpoint['model'])
        model.eval()

        loader = DataLoader(full_ds_myo, batch_size=cfg.batch_size, shuffle=False,
                            num_workers=cfg.num_workers, pin_memory=True)

        sample_idx = 0
        with torch.no_grad():
            for images, _ in loader:
                images = images.to(device)
                out = model(images)
                main_out = out[0] if isinstance(out, tuple) else out
                prob = torch.sigmoid(main_out)

                out_flip = model(torch.flip(images, dims=[-1]))
                main_out_f = out_flip[0] if isinstance(out_flip, tuple) else out_flip
                prob_f = torch.flip(torch.sigmoid(main_out_f), dims=[-1])

                prob_avg = (prob + prob_f) / 2.0

                for i in range(images.size(0)):
                    if sample_idx >= len(full_ds_myo):
                        break
                    sample = full_ds_myo.samples[sample_idx]
                    case_id = sample['case_id']
                    z_idx = sample['z_index']

                    case_dir = os.path.join(fold_prob_dir, case_id)
                    os.makedirs(case_dir, exist_ok=True)
                    prob_np = prob_avg[i, 0].cpu().numpy().astype(np.float32)
                    nii = nib.Nifti1Image(prob_np, np.eye(4))
                    nib.save(nii, os.path.join(case_dir, f'{case_id}_z{z_idx:03d}.nii.gz'))
                    sample_idx += 1

        del model
        torch.cuda.empty_cache()

    print("S1 soft probability maps generated")


    mode = "ROI crop" if cfg.use_roi_crop else "full image"
    print(f"\n{'='*60}")
    print(f"Stage 2: 2-ch Pathology UNet (C0+LGE+T2 {mode} -> edema+infarct)")
    print(f"{'='*60}")

    stage2_results = []

    for fold in range(k):
        train_cases, val_cases = fold_splits[fold]
        fold_prob_root = os.path.join(prob_base, f'fold{fold}')
        print(f"\n--- Stage2 Fold {fold + 1}/{k} ---")
        print(f"Train cases: {len(train_cases)} | Val cases: {len(val_cases)}")

        best_path = os.path.join(save_dir, f'best_model_stage2_fold{fold}.pth')
        if os.path.exists(best_path):
            ckpt = torch.load(best_path, map_location='cpu', weights_only=False)
            stage2_results.append((ckpt['best_dice'], ckpt.get('epoch', -1),
                                   ckpt.get('per_class_dice', [])))
            print(f"  Skipping (already done, best dice {ckpt['best_dice']:.4f})")
            continue

        s2_img_size = cfg.roi_crop_size if cfg.use_roi_crop else cfg.image_size
        s2_mask_root = fold_prob_root if cfg.use_roi_crop else None
        train_ds = CMRDataset(data_root=data_root, image_size=s2_img_size,
                              label_mode='pathology_only', mask_root=s2_mask_root,
                              training=True, use_roi_crop=cfg.use_roi_crop)
        val_ds = CMRDataset(data_root=data_root, image_size=s2_img_size,
                            label_mode='pathology_only', mask_root=s2_mask_root,
                            training=False, use_roi_crop=cfg.use_roi_crop)

        train_loader = DataLoader(
            SubsetCMR(train_ds, train_cases, transform=train_aug),
            batch_size=cfg.batch_size, shuffle=True,
            num_workers=cfg.num_workers, pin_memory=True, drop_last=True)
        val_loader = DataLoader(
            SubsetCMR(val_ds, val_cases),
            batch_size=cfg.batch_size, shuffle=False,
            num_workers=cfg.num_workers, pin_memory=True)

        model = SimpleUNet(
            in_channels=cfg.stage2_in_channels, num_classes=cfg.stage2_num_classes,
            base_channels=cfg.base_channels, depth=cfg.encoder_depth,
            dropout=cfg.dropout, use_t2_enhance=cfg.use_t2_enhance).to(device)

        print(f"Model: {sum(p.numel() for p in model.parameters())/1e6:.2f}M")

        ema_state_dict = {k: v.clone().detach()
                          for k, v in model.state_dict().items()}


        encoder_keys = ['enc_blocks', 'bottleneck', 't2_enhance']
        encoder_params = []
        decoder_params = []
        for name, param in model.named_parameters():
            if any(ek in name for ek in encoder_keys):
                encoder_params.append(param)
            else:
                decoder_params.append(param)
        print(f"Encoder params: {len(encoder_params)}, Decoder params: {len(decoder_params)}")

        optimizer = torch.optim.AdamW([
            {'params': encoder_params, 'lr': cfg.learning_rate * cfg.stage2_encoder_lr_ratio},
            {'params': decoder_params, 'lr': cfg.learning_rate},
        ], weight_decay=cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

        criterion = HybridLoss(
            num_anatomy=cfg.stage2_num_anatomy, num_pathology=cfg.stage2_num_pathology,
            dice_smooth=cfg.dice_smooth, focal_alpha=cfg.focal_alpha,
            focal_gamma=cfg.focal_gamma,
            tversky_alphas=cfg.stage2_tversky_alphas,
            tversky_betas=cfg.stage2_tversky_betas, aux_weight=cfg.aux_weight,
            dice_weight=cfg.stage2_dice_weight,
            tversky_weight=cfg.stage2_tversky_weight,
            focal_weight=cfg.stage2_focal_weight).to(device)

        scaler = torch.amp.GradScaler('cuda', enabled=cfg.use_amp)
        latest_path = os.path.join(save_dir, f'latest_stage2_fold{fold}.pth')
        start_epoch = 0
        if os.path.exists(latest_path):
            ckpt = torch.load(latest_path, map_location=device, weights_only=False)
            model.load_state_dict(ckpt['model'])
            ema_state_dict = ckpt.get('ema_state_dict',
                {k: v.clone().detach() for k, v in model.state_dict().items()})
            optimizer.load_state_dict(ckpt['optimizer'])
            best_dice = ckpt['best_dice']
            best_epoch = ckpt.get('epoch', 0)
            start_epoch = ckpt.get('epoch', 0) + 1
            for _ in range(start_epoch):
                scheduler.step()
            print(f"  Resumed from latest checkpoint @ epoch {start_epoch}")
        else:
            best_dice = 0.0
        best_epoch = 0 if start_epoch == 0 else best_epoch
        epochs_no_improve = 0

        for epoch in range(start_epoch, cfg.epochs):
            if epoch == 0 or (epoch + 1) % 10 == 0:
                enc_lr = optimizer.param_groups[0]['lr']
                dec_lr = optimizer.param_groups[1]['lr']
                print(f"\nEpoch {epoch + 1}/{cfg.epochs}  "
                      f"Enc LR: {enc_lr:.2e} | Dec LR: {dec_lr:.2e}")

            start_time = time.time()
            train_loss = train_epoch(model, train_loader, optimizer,
                                     criterion, device, scaler, ema_state_dict)

            orig_state = {k: v.clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state_dict)
            val_loss, val_dice, per_class_dice = validate(
                model, val_loader, criterion, device, cfg.stage2_num_classes)
            model.load_state_dict(orig_state)

            scheduler.step()
            epoch_time = time.time() - start_time

            if val_dice > best_dice:
                best_dice = val_dice
                best_epoch = epoch + 1
                epochs_no_improve = 0
                save_checkpoint({
                    'epoch': epoch, 'model': ema_state_dict,
                    'ema_state_dict': ema_state_dict,
                    'optimizer': optimizer.state_dict(),
                    'best_dice': best_dice, 'per_class_dice': per_class_dice,
                }, filename=os.path.join(save_dir, f'best_model_stage2_fold{fold}.pth'),
                   latest_filename=os.path.join(save_dir, f'latest_stage2_fold{fold}.pth'))
            else:
                epochs_no_improve += 1

            comps = criterion.last_components
            comp_str = " ".join(f"{k}: {v:.3f}" for k, v in comps.items()
                                if k != 'aux_sum')
            labels_str = " ".join(f"{d:.4f}" for d in per_class_dice)
            print(f"Epoch {epoch + 1:3d} | {epoch_time:.1f}s | "
                  f"T: {train_loss:.4f} V: {val_loss:.4f} | Dice {val_dice:.4f}")
            print(f"  PerClass | {labels_str}")
            print(f"  LossComp | {comp_str}")

            if epochs_no_improve >= cfg.early_stopping_patience:
                print(f"Early stop: no improvement for {cfg.early_stopping_patience} epochs")
                break

        stage2_results.append((best_dice, best_epoch, per_class_dice))
        print(f"\nStage2 Fold {fold + 1} done | Best Dice: {best_dice:.4f} @ Epoch {best_epoch}")

        del model, optimizer, ema_state_dict, scaler, criterion
        torch.cuda.empty_cache()


    print(f"\n{'='*60}")
    print(f"Stage 2 CV Summary")
    print(f"{'='*60}")
    s2_dices = [r[0] for r in stage2_results]
    for i, (d, e, pcd) in enumerate(stage2_results):
        labels_str = " ".join(f"{x:.4f}" for x in pcd)
        print(f"  Fold {i + 1}: Dice {d:.4f} @ Epoch {e}  [{labels_str}]")
    print(f"  CV Mean Dice: {np.mean(s2_dices):.4f} +/- {np.std(s2_dices):.4f}")

    print(f"\n{'='*60}")
    print(f"Training Complete")
    print(f"{'='*60}")
    print(f"  Stage 1 (Myo):    CV {np.mean(s1_dices):.4f} +/- {np.std(s1_dices):.4f}")
    print(f"  Stage 2 (Patho):  CV {np.mean(s2_dices):.4f} +/- {np.std(s2_dices):.4f}")

    return s1_dices, s2_dices


def main():
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    random.seed(cfg.seed)

    device = torch.device(cfg.device if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    os.makedirs(cfg.log_dir, exist_ok=True)
    os.makedirs(cfg.save_dir, exist_ok=True)

    log_filename = datetime.now().strftime("%m.%d.%H%M") + ".log"
    log_filepath = os.path.join(cfg.log_dir, log_filename)
    tee = Tee(log_filepath)
    sys.stdout = tee

    writer = SummaryWriter(log_dir=cfg.log_dir)

    train_aug = MRIAugmentation(rotation=cfg.rotation, flip_prob=cfg.flip_prob,
                                elastic_alpha=cfg.elastic_alpha, elastic_sigma=cfg.elastic_sigma,
                                elastic_prob=cfg.elastic_prob)

    try:
        run_training(data_root=cfg.data_root, save_dir=cfg.save_dir,
                     device=device, train_aug=train_aug)
    finally:
        writer.close()
        sys.stdout = tee.stdout
        tee.file.close()


def train_epoch(model, loader, optimizer, criterion, device, scaler, ema_state_dict):
    model.train()
    total_loss = 0.0

    for step, (images, targets) in enumerate(loader):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        with torch.amp.autocast('cuda', enabled=cfg.use_amp):
            outputs = model(images)
            loss = criterion(outputs, targets)
            loss = loss / cfg.grad_accumulation

        scaler.scale(loss).backward()

        if (step + 1) % cfg.grad_accumulation == 0 or (step + 1 == len(loader)):
            if cfg.clip_grad:
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

            with torch.no_grad():
                for name, param in model.named_parameters():
                    ema_state_dict[name].mul_(cfg.ema_decay).add_(
                        param.data, alpha=1 - cfg.ema_decay)

        total_loss += loss.item() * cfg.grad_accumulation

    return total_loss / len(loader)


def validate(model, loader, criterion, device, num_classes):
    model.eval()
    total_loss = 0.0
    global_tp = np.zeros(num_classes, dtype=np.float64)
    global_fp = np.zeros(num_classes, dtype=np.float64)
    global_fn = np.zeros(num_classes, dtype=np.float64)

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)
            total_loss += loss.item()

            main_out = outputs[0] if isinstance(outputs, tuple) else outputs
            tp_b, fp_b, fn_b = _accumulate_confusion(main_out, targets)
            global_tp += tp_b
            global_fp += fp_b
            global_fn += fn_b

    eps = 1e-8
    per_class_dice = (2.0 * global_tp) / (2.0 * global_tp + global_fp + global_fn + eps)
    mean_dice = per_class_dice.mean()
    return total_loss / len(loader), mean_dice, per_class_dice.tolist()


def _accumulate_confusion(pred_logits, target, threshold=0.5):
    pred = (torch.sigmoid(pred_logits) > threshold).float()
    target = (target > 0.5).float()
    tp = (pred * target).sum(dim=(0, 2, 3)).cpu().numpy().astype(np.float64)
    fp = (pred * (1 - target)).sum(dim=(0, 2, 3)).cpu().numpy().astype(np.float64)
    fn = ((1 - pred) * target).sum(dim=(0, 2, 3)).cpu().numpy().astype(np.float64)
    return tp, fp, fn


def save_checkpoint(state, filename, latest_filename=None):
    torch.save(state, filename)
    print(f"Checkpoint saved to {filename}")
    if latest_filename is not None:
        torch.save(state, latest_filename)


if __name__ == "__main__":
    main()
