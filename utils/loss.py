import torch
import torch.nn as nn


def _pearson_loss(x, y, batch_wise=True, eps=1e-12):
    target_dim = 0 if batch_wise else 1
    xm = x.mean(dim=target_dim, keepdim=True)
    ym = y.mean(dim=target_dim, keepdim=True)
    xs = x.std(dim=target_dim, unbiased=False, keepdim=True)
    ys = y.std(dim=target_dim, unbiased=False, keepdim=True)

    x_norm = (x - xm) / (xs + eps)
    y_norm = (y - ym) / (ys + eps)

    pcc_per_gene = (x_norm * y_norm).mean(dim=0)
    valid = ((xs.squeeze(0) if target_dim == 0 else xs.squeeze(1)) > 1e-6) & \
            ((ys.squeeze(0) if target_dim == 0 else ys.squeeze(1)) > 1e-6)
    pcc_per_gene = torch.where(valid, pcc_per_gene, torch.zeros_like(pcc_per_gene))
    return 1 - pcc_per_gene.mean()


class _SubLossFunction(nn.Module):
    def __init__(self, w_base, w_MSE, w_PL):
        super().__init__()
        self._MSE_function = nn.MSELoss()
        self._PL_function = _pearson_loss
        self.w_base = w_base
        self.w_MSE = w_MSE
        self.w_PL = w_PL
        self.mse = 0.
        self.pl = 0.

    def forward(self, x, y):
        self.mse = self._MSE_function(x, y) * self.w_MSE * self.w_base if self.w_MSE > 0 else 0.
        self.pl = self._PL_function(x, y) * self.w_PL * self.w_base if self.w_PL > 0 else 0.
        self.value = self.mse + self.pl
        return self.value


class _DiffLoss(nn.Module):
    def __init__(self, w_base):
        super().__init__()
        self._MSE_function = nn.MSELoss()
        self.w_base = w_base
        self.value = 0.

    def forward(self, x, y):
        x = x / x.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        y = y / y.std(dim=0, keepdim=True, unbiased=False).clamp_min(1e-6)
        self.value = self._MSE_function(x, y) * self.w_base
        return self.value


class _DIORLOSS(nn.Module):
    def __init__(self, w_base, w_reg, w_diff, w_MSE, w_PL):
        super().__init__()
        self.reg = _SubLossFunction(w_base * w_reg, w_MSE, w_PL)
        self.diff = _DiffLoss(w_base * w_diff)
        self.w_reg = w_reg
        self.w_diff = w_diff
        self.value = 0.

    def forward(self, x_reg, y_reg, x_diff, y_diff):
        reg = self.reg(x_reg, y_reg) if self.w_reg > 0 else 0.
        diff = self.diff(x_diff, y_diff) if self.w_diff > 0 else 0.
        self.value = reg + diff
        return self.value


class _CosineLoss(nn.Module):
    def __init__(self, w_base):
        super().__init__()
        self.w_base = w_base
        self.value = 0.

    def forward(self, x, y):
        self.value = torch.mean(1 - torch.nn.functional.cosine_similarity(x, y, dim=1)) * self.w_base
        return self.value


class STORLoss(nn.Module):
    def __init__(self, w_I, w_F, w_reg, w_diff, w_MSE, w_PL):
        super().__init__()

        self.w_I, self.w_F = w_I, w_F
        self.w_reg, self.w_diff = w_reg, w_diff
        self.w_MSE, self.w_PL = w_MSE, w_PL

        self.I = _DIORLOSS(w_I, w_reg, w_diff, w_MSE, w_PL)
        self.F = _CosineLoss(w_F)

        self.value = 0.

    def get_loss_log(self):
        line = []

        line_total = []
        line_total.append(f"TOTAL={float(self.value):.4f}")
        if self.w_I > 0:
            line_total.append(f"I={float(self.I.value):.4f}")
        if self.w_F > 0:
            line_total.append(f"F={float(self.F.value):.4f}")
        line.append(" ".join(line_total))

        line_i = []
        if self.w_I > 0:
            if self.w_reg > 0:
                line_i.append(f"I_reg={float(self.I.reg.value):.4f}")
                line_i.append(f"I_reg_mse={float(self.I.reg.mse):.4f}")
                line_i.append(f"I_reg_pl={float(self.I.reg.pl):.4f}")
            if self.w_diff > 0:
                line_i.append(f"I_diff={float(self.I.diff.value):.4f}")
        line.append(" ".join(line_i))

        return "\n".join(line)

    def forward(self, y_gene, output):
        y_diff = y_gene - y_gene.mean(dim=0, keepdim=True)
        loss_I = self.I(output["preds"], y_gene, output["diffs"], y_diff) if self.w_I > 0 else 0.
        loss_F = self.F(output["feats"], output["feats_gene"]) if self.w_F > 0 else 0.

        self.value = loss_I + loss_F

        return self.value
