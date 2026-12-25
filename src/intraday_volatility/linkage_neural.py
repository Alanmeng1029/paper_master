"""Controlled log-RV regressions. Training uses compact T x N x C panels."""

import numpy as np
import torch
from torch import nn
from .fixed81_estimators import BestValidationWeights, PaperLSTM
from .linkage_data import INPUTS


def moments(x, y, train, by_stock):
    """Estimate channel and target moments on eligible fit rows, without duplicating lags."""
    t, j = train.T
    values = np.column_stack([x[t, j], y[t + 1, j]])

    def stats(z):
        mu = z.mean(0)
        sd = z.std(0)
        if not np.isfinite([mu, sd]).all() or (sd <= 1e-12).any():
            raise ValueError("invalid fit moments")
        return np.stack((mu, sd))

    if by_stock:
        return np.stack([stats(values[j == i]) for i in range(x.shape[1])], axis=1)
    return np.repeat(stats(values)[:, None, :], x.shape[1], axis=1)


def row_loss(pred, y, center, scale, loss):
    if loss == "mse":
        return ((y - center) / scale - pred).square()
    if loss != "qlike":
        raise ValueError(loss)
    # QLIKE uses the error in original log-RV units, not z-scores.
    error = y - (center + scale * pred)
    return torch.expm1(error) - error


class MultiScale(nn.Module):
    """One descriptor per observed lag. Pad on the left, weight 3/5/10 trading days."""

    def __init__(self, bins, filters):
        super().__init__()
        self.kernels = [d * bins for d in (3, 5, 10)]
        self.branches = nn.ModuleList(
            nn.Sequential(
                nn.ConstantPad1d((k - 1, 0), 0),
                nn.Conv1d(1, filters, k),
                nn.GELU(),
                nn.Conv1d(filters, 1, 1),
            )
            for k in self.kernels
        )
        self.score = nn.Sequential(
            nn.Linear(20 * bins, 32), nn.Tanh(), nn.Linear(32, 1, bias=False)
        )

    def forward(self, x):
        z = torch.cat([b(x[:, None, :]) for b in self.branches], dim=1)
        weights = self.score(z).softmax(dim=1)
        return (weights * z).sum(dim=1, keepdim=False).unsqueeze(-1)


class Forecast(nn.Module):
    def __init__(self, arm, bins, filters, *, target_slot=False):
        super().__init__()
        self.msa = MultiScale(bins, filters) if arm.model.startswith("msa_") else None
        self.length = 20 if arm.layout == "legacy" and bins == 8 else 20 * bins
        width = (
            (len(INPUTS[arm.scheme]) + int(self.msa is not None))
            * 20
            * bins
            // self.length
        )
        self.is_lstm = arm.model.endswith("lstm")
        if self.is_lstm:
            self.net = PaperLSTM(self.length, width)
        else:
            self.first = nn.GRU(width, 128, batch_first=True)
            self.second = nn.GRU(128, 64, batch_first=True)
            self.head = nn.Linear(64, 1)
        # Reference category is the opening bin. No random draws or extra inputs.
        self.slot_bias = nn.Parameter(torch.zeros(bins - 1)) if target_slot else None

    def adjusted_center(self, center, slot):
        if self.slot_bias is None:
            return center
        return center + nn.functional.pad(self.slot_bias, (1, 0))[slot]

    def forward(self, x):
        if self.msa is not None:
            x = torch.cat((x, self.msa(x[:, :, 0])), dim=-1)
        x = x.reshape(len(x), self.length, -1)
        if self.is_lstm:
            return self.net(x).flatten()
        return self.head(self.second(self.first(x)[0])[0][:, -1]).flatten()


def fit(panel, arm, members, splits, seed, cfg, dest, device, *, target_slot=False):
    torch.manual_seed(seed)
    is_cuda = str(device).startswith("cuda")
    if is_cuda:
        torch.set_float32_matmul_precision("high")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    raw = np.stack([panel.channels[c][:, members] for c in INPUTS[arm.scheme]], axis=-1)
    local = np.full(len(panel.codes), -1, dtype=np.int64)
    local[members] = np.arange(len(members))
    index = {
        key: np.column_stack([v[:, 0], local[v[:, 1]]]) for key, v in splits.items()
    }
    if any((v[:, 1] < 0).any() for v in index.values()):
        raise ValueError("wrong pooling group")
    mu, sd = moments(raw, raw[:, :, 0], index["fit"], arm.norm == "stock")
    np.savez(dest / "stats.npz", members=members, mean=mu, sd=sd)

    history = 20 * panel.bins

    def tensor(x):
        return torch.as_tensor(x, device=device, dtype=torch.float32)

    def transform(means, std):
        x_ntc = tensor((raw - means[:, :-1]) / std[:, :-1]).transpose(0, 1).contiguous()
        return (
            x_ntc.unfold(1, history, 1),
            tensor(means[:, -1]),
            tensor(std[:, -1]),
        )

    tensors = transform(mu, sd)
    idx = {
        k: torch.as_tensor(v, device=device, dtype=torch.long) for k, v in index.items()
    }
    target = tensor(raw[:, :, 0])
    slots = None
    if target_slot:
        slots = torch.tensor(
            panel.keys["slot"].to_numpy(), device=device, dtype=torch.long
        )

    def batches(key, normalized, net):
        x_win, center, scale = normalized
        ids = idx[key]
        step = cfg["batch"] if key == "fit" else cfg["batch"] * 4
        if key == "fit":
            ids = ids[torch.randperm(len(ids), device=device)]
        for rows in ids.split(step):
            t, j = rows.T
            yield (
                x_win[j, t - (history - 1)].transpose(1, 2).contiguous(),
                target[t + 1, j],
                net.adjusted_center(center[j], slots[t + 1] if target_slot else None),
                scale[j],
            )

    def make():
        return Forecast(arm, panel.bins, cfg["filters"], target_slot=target_slot).to(
            device
        )

    def train(lr):
        torch.manual_seed(seed)
        model = make()
        opt = torch.optim.Adam(model.parameters(), lr=lr, fused=is_cuda)
        stop = BestValidationWeights(cfg["patience"])
        trace_history = []
        for epoch in range(cfg["epochs"]):
            metrics = {}
            for split in ["fit", "val"]:
                model.train(split == "fit")
                total = torch.zeros((), device=device, dtype=torch.float64)
                ctx = torch.enable_grad() if split == "fit" else torch.inference_mode()
                with ctx:
                    for x, y, center, scale in batches(split, tensors, model):
                        if split == "fit":
                            opt.zero_grad(set_to_none=True)
                        losses = row_loss(model(x), y, center, scale, arm.loss)
                        if split == "fit":
                            losses.mean().backward()
                            nn.utils.clip_grad_norm_(
                                model.parameters(),
                                cfg["clip"],
                                error_if_nonfinite=False,
                            )
                            opt.step()
                        total += losses.detach().sum(dtype=torch.float64)
                metrics[split] = total.item() / len(idx[split])
                if not np.isfinite(metrics[split]):
                    raise ValueError("nonfinite loss")
            trace_history.append(metrics)
            if epoch % 5 == 0:
                print("epoch", epoch, metrics, flush=True)
            if stop.update(metrics["val"], model, epoch):
                break
        return stop, trace_history

    # Fixed budgets are the default. Optional search never uses the test split.
    trials = []
    winner = None
    for lr in cfg.get("lr_grid", [cfg["lr"]]):
        trial, trace = train(lr)
        trials.append(
            dict(
                lr=lr,
                history=trace,
                best_epoch=trial.best_epoch,
                best_validation=trial.best_loss,
            )
        )
        if winner is None or trial.best_loss < winner.best_loss:
            winner = trial
            chosen = lr
    model = make()
    winner.restore(model)

    @torch.inference_mode()
    def predict(net, normalized):
        net.eval()
        return (
            torch.cat(
                [
                    center + scale * net(x)
                    for x, _, center, scale in batches("test", normalized, net)
                ]
            )
            .cpu()
            .numpy()
            .astype(float)
        )

    pred = predict(model, tensors)
    torch.save(model.state_dict(), dest / "weights.pt")
    reloaded = make()
    reloaded.load_state_dict(
        torch.load(dest / "weights.pt", map_location=device, weights_only=True)
    )
    with np.load(dest / "stats.npz") as z:
        again = predict(reloaded, transform(z["mean"], z["sd"]))
    np.testing.assert_allclose(again, pred, rtol=1e-6, atol=1e-6)
    return pred, dict(
        **(
            {"target_slot_log_rv": [0.0, *model.slot_bias.detach().cpu().tolist()]}
            if target_slot
            else {}
        ),
        trials=trials,
        selected_lr=chosen,
        best_epoch=winner.best_epoch,
        params=sum(p.numel() for p in model.parameters()),
        reload_error=float(abs(again - pred).max()),
        device=str(device),
        tf32=is_cuda,
    )
