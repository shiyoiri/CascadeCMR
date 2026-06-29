import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):


    def __init__(self, alpha=0.75, gamma=2.0):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma

    def forward(self, pred_logits, target):

        pred = torch.sigmoid(pred_logits)

        eps = 1e-7
        pred = torch.clamp(pred, eps, 1.0 - eps)


        pt = torch.where(target == 1, pred, 1.0 - pred)
        alpha_t = torch.where(target == 1, self.alpha, 1.0 - self.alpha)

        focal_weight = alpha_t * (1.0 - pt) ** self.gamma
        bce = -torch.log(pt)

        return (focal_weight * bce).mean()


class HybridLoss(nn.Module):


    def __init__(self,
                 num_anatomy=1,
                 num_pathology=2,
                 dice_smooth=1e-3,
                 focal_alpha=0.75,
                 focal_gamma=2.0,
                 tversky_alphas=(0.5, 0.5, 0.5),
                 tversky_betas=(0.5, 0.5, 0.5),
                 aux_weight=0.3,
                 dice_weight=0.15,
                 tversky_weight=0.15,
                 focal_weight=0.7):
        super().__init__()
        self.dice_loss_fn = DiceLoss(dice_smooth)
        self.focal_loss_fn = FocalLoss(alpha=focal_alpha, gamma=focal_gamma)
        self.num_anatomy = num_anatomy
        self.num_pathology = num_pathology
        self.aux_weight = aux_weight
        self.dice_weight = dice_weight
        self.tversky_weight = tversky_weight
        self.focal_weight = focal_weight
        self.last_components = {}

        self.tversky_losses = nn.ModuleList([
            TverskyLoss(alpha=a, beta=b, smooth=dice_smooth)
            for a, b in zip(tversky_alphas, tversky_betas)
        ])

    def forward(self, pred, target):
        if isinstance(pred, tuple):
            main_pred, aux_preds = pred
        else:
            main_pred, aux_preds = pred, []

        total = self._compute_loss(main_pred, target, is_main=True)
        aux_total = torch.tensor(0.0, device=main_pred.device)

        for aux_pred in aux_preds:
            aux_loss = self.aux_weight * self._compute_loss(aux_pred, target, is_main=False)
            aux_total = aux_total + aux_loss
            total = total + aux_loss

        self.last_components['aux_sum'] = aux_total.item()
        return total

    def _compute_loss(self, pred, target, is_main):
        prob = torch.sigmoid(pred)
        num_classes = pred.shape[1]


        dice_sum = torch.tensor(0.0, device=pred.device)
        if self.num_anatomy > 0:
            dice_sum = dice_sum + self.dice_loss_fn(
                prob[:, :self.num_anatomy], target[:, :self.num_anatomy])
        if self.num_pathology > 0:
            dice_sum = dice_sum + self.dice_loss_fn(
                prob[:, self.num_anatomy:], target[:, self.num_anatomy:])


        tversky_vals = []
        for c in range(num_classes):
            tv = self.tversky_losses[c](prob[:, c:c+1], target[:, c:c+1])
            tversky_vals.append(tv)
        tversky = torch.stack(tversky_vals).mean()


        focal_sum = torch.tensor(0.0, device=pred.device)
        if self.num_anatomy > 0:
            focal_sum = focal_sum + self.focal_loss_fn(
                pred[:, :self.num_anatomy], target[:, :self.num_anatomy])
        if self.num_pathology > 0:
            focal_sum = focal_sum + self.focal_loss_fn(
                pred[:, self.num_anatomy:], target[:, self.num_anatomy:])

        loss = (dice_sum * self.dice_weight +
                tversky * self.tversky_weight +
                focal_sum * self.focal_weight)

        if is_main:
            comps = {
                'tversky': tversky.item(),
                'dice_sum': dice_sum.item(),
                'focal_sum': focal_sum.item(),
            }
            self.last_components = comps

        return loss


class DiceLoss(nn.Module):
    def __init__(self, smooth=1e-3):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred, target):
        intersection = torch.sum(pred * target, dim=(2, 3))
        union = torch.sum(pred + target, dim=(2, 3))
        dice = (2. * intersection + self.smooth) / (union + self.smooth)
        return 1 - dice.mean()


class TverskyLoss(nn.Module):


    def __init__(self, alpha=0.3, beta=0.7, smooth=1e-3):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.smooth = smooth

    def forward(self, pred, target):
        tp = torch.sum(pred * target, dim=(2, 3))
        fp = torch.sum(pred * (1 - target), dim=(2, 3))
        fn = torch.sum((1 - pred) * target, dim=(2, 3))

        tversky = (tp + self.smooth) / (tp + self.alpha * fp + self.beta * fn + self.smooth)
        return 1 - tversky.mean()
