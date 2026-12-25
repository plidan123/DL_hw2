"""HW4: representation ranks and post-training SVD compression on UEA data.

Run: python3 hw4_rank_compression/experiment.py --device mps
All compressed variants are evaluated without fine-tuning.
"""

from __future__ import annotations

import argparse
import copy
import json
import platform
import random
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
EPSILONS = (0.01, 0.05, 0.10, 0.20)
Q_RANKS = (4, 8, 16, 24, 32, 48, 64)
STRATEGIES = {
    "uniform_r8": (8, 8, 8, 8),
    "uniform_r16": (16, 16, 16, 16),
    "uniform_r24": (24, 24, 24, 24),
    "early_heavy": (8, 8, 24, 24),
    "late_heavy": (24, 24, 8, 8),
}


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def set_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)


def load_data(seed):
    raw = np.load(HERE / "data/ArticularyWordRecognition_0.0.npy", allow_pickle=True).item()
    x_all = np.asarray(raw["All_train_data"], np.float32)
    y_all = np.asarray(raw["All_train_label"], np.int64)
    x_test = np.asarray(raw["test_data"], np.float32)
    y_test = np.asarray(raw["test_label"], np.int64)
    train_idx, val_idx = train_test_split(np.arange(len(y_all)), test_size=0.2,
                                         stratify=y_all, random_state=seed)
    mu = x_all[train_idx].mean(axis=(0, 2), keepdims=True)
    sd = x_all[train_idx].std(axis=(0, 2), keepdims=True).clip(min=1e-6)
    norm = lambda x: np.ascontiguousarray((x - mu) / sd, dtype=np.float32)
    return (norm(x_all[train_idx]), y_all[train_idx], norm(x_all[val_idx]),
            y_all[val_idx], norm(x_test), y_test)


class LowRankLinear(nn.Module):
    """Two factors of truncated SVD: W_r = (U sqrt(S))(sqrt(S) V^T)."""
    def __init__(self, first, second):
        super().__init__()
        self.first = first
        self.second = second

    @classmethod
    def from_linear(cls, original: nn.Linear, rank: int):
        weight = original.weight.detach().float().cpu()
        u, s, vh = torch.linalg.svd(weight, full_matrices=False)
        rank = min(rank, len(s))
        first = nn.Linear(original.in_features, rank, bias=False)
        second = nn.Linear(rank, original.out_features, bias=original.bias is not None)
        root_s = torch.sqrt(s[:rank])
        with torch.no_grad():
            first.weight.copy_(root_s[:, None] * vh[:rank])
            second.weight.copy_(u[:, :rank] * root_s[None, :])
            if original.bias is not None:
                second.bias.copy_(original.bias.detach().cpu())
        return cls(first, second)

    def forward(self, x):
        return self.second(self.first(x))


class Attention(nn.Module):
    def __init__(self, dim=64, heads=4):
        super().__init__()
        self.dim, self.heads = dim, heads
        self.q = nn.Linear(dim, dim)
        self.k = nn.Linear(dim, dim)
        self.v = nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)

    def forward(self, x):
        batch, steps, _ = x.shape
        def heads(z):
            return z.reshape(batch, steps, self.heads, self.dim // self.heads).transpose(1, 2)
        q, k, v = heads(self.q(x)), heads(self.k(x)), heads(self.v(x))
        y = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0)
        return self.out(y.transpose(1, 2).reshape(batch, steps, self.dim))


class Block(nn.Module):
    def __init__(self, dim=64):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = Attention(dim)
        self.norm2 = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 128), nn.GELU(), nn.Linear(128, dim))

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.ff(self.norm2(x))


class TimeSeriesTransformer(nn.Module):
    def __init__(self, channels=9, classes=25, dim=64, patch=4, depth=4):
        super().__init__()
        self.patch_size = patch
        self.patch_embed = nn.Linear(channels * patch, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 37, dim))
        nn.init.trunc_normal_(self.pos, std=0.02)
        self.blocks = nn.ModuleList([Block(dim) for _ in range(depth)])
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))

    def forward(self, x, return_states=False):
        # 144 steps -> 36 non-overlapping patches; each patch has 9*4 input values.
        patches = x.unfold(-1, self.patch_size, self.patch_size)
        patches = patches.permute(0, 2, 1, 3).reshape(x.shape[0], -1, self.patch_embed.in_features)
        z = self.patch_embed(patches)
        z = torch.cat([self.cls.expand(x.shape[0], -1, -1), z], dim=1)
        z = z + self.pos[:, :z.shape[1]]
        states = [z] if return_states else None
        for block in self.blocks:
            z = block(z)
            if return_states:
                states.append(z)
        logits = self.head(z[:, 0])
        return (logits, states) if return_states else logits


def score(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0)}


def predictions(model, x, device, batch_size=64, collect_states=False):
    model.eval()
    logits, collected = [], [[] for _ in range(5)] if collect_states else None
    with torch.inference_mode():
        for xb in torch.from_numpy(x).split(batch_size):
            result = model(xb.to(device), return_states=collect_states)
            if collect_states:
                output, states = result
                for index, state in enumerate(states):
                    collected[index].append(state.cpu().numpy())
            else:
                output = result
            logits.append(output.cpu().numpy())
    logit_array = np.concatenate(logits)
    state_array = [np.concatenate(parts) for parts in collected] if collect_states else None
    return logit_array, state_array


def inference_seconds(model, x, device, repeats=10):
    model.eval()
    xt = torch.from_numpy(x).to(device)
    with torch.inference_mode():
        _ = model(xt); sync(device)
        start = time.perf_counter()
        for _ in range(repeats):
            _ = model(xt)
        sync(device)
    return (time.perf_counter() - start) / repeats


def train_original(data, seed, device, args):
    set_seed(seed)
    xtr, ytr, xva, yva, _, _ = data
    model = TimeSeriesTransformer(channels=xtr.shape[1], classes=len(np.unique(ytr))).to(device)
    loader = DataLoader(TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr)),
                        batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(seed))
    val_x, val_y = torch.from_numpy(xva).to(device), torch.from_numpy(yva).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    sync(device); start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb.to(device)), yb.to(device))
            loss.backward(); opt.step()
        model.eval()
        with torch.inference_mode():
            logits = model(val_x)
            val_loss = F.cross_entropy(logits, val_y).item()
            val_acc = (logits.argmax(1) == val_y).float().mean().item()
        history.append({"seed": seed, "epoch": epoch,
                        "val_loss": val_loss, "val_accuracy": val_acc})
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    sync(device); seconds = time.perf_counter() - start
    model.load_state_dict(best_state); model.eval()
    return model, seconds, best_epoch, history


def compress(model, ranks, device, q_only=False):
    result = copy.deepcopy(model).cpu()
    for i, rank in enumerate(ranks):
        if rank is None:
            continue
        attn = result.blocks[i].attn
        names = ("q",) if q_only else ("q", "k", "v", "out")
        for name in names:
            setattr(attn, name, LowRankLinear.from_linear(getattr(attn, name), rank))
    return result.to(device).eval()


def model_metrics(model, name, ranks, seed, data, device, args, train_seconds=0, best_epoch=None):
    _, _, xva, yva, xte, yte = data
    val_logits, _ = predictions(model, xva, device)
    test_logits, _ = predictions(model, xte, device)
    nparams = sum(p.numel() for p in model.parameters())
    return {"seed": seed, "model": name, "ranks": str(ranks), "parameters": nparams,
            "parameter_bytes_fp32": nparams * 4, "train_seconds": train_seconds,
            "best_epoch": best_epoch, "inference_seconds_300": inference_seconds(model, xte, device, args.timing_repeats),
            **{f"val_{k}": v for k, v in score(yva, val_logits.argmax(1)).items()},
            **{f"test_{k}": v for k, v in score(yte, test_logits.argmax(1)).items()}}


def analyze_representations(states, seed):
    spectra, ranks = [], []
    for depth, state in enumerate(states):
        # Each sample contributes a 37 x 64 token-by-hidden matrix.
        singular = np.linalg.svd(state.astype(np.float64), compute_uv=False)
        normalized = singular / np.maximum(singular[:, :1], 1e-12)
        for j in range(normalized.shape[1]):
            spectra.append({"seed": seed, "depth": depth, "singular_index": j+1,
                            "relative_sigma_mean": normalized[:, j].mean(),
                            "relative_sigma_std": normalized[:, j].std()})
        for eps in EPSILONS:
            rr = (normalized > eps).sum(axis=1)
            ranks.append({"seed": seed, "depth": depth, "epsilon": eps,
                          "rank_mean": rr.mean(), "rank_std": rr.std(),
                          "rank_median": np.median(rr)})
    return spectra, ranks


def q_svd_analysis(model, seed):
    w = model.blocks[0].attn.q.weight.detach().cpu().numpy().astype(np.float64)
    singular = np.linalg.svd(w, compute_uv=False)
    total = np.linalg.norm(singular)
    return ([{"seed": seed, "singular_index": j+1,
              "relative_sigma": float(s / singular[0])} for j, s in enumerate(singular)],
            [{"seed": seed, "rank": rank,
              "frobenius_relative_error": float(np.linalg.norm(singular[rank:]) / total)}
             for rank in Q_RANKS])


def plots(runs, spectra, ranks, q_singular, q_errors, history, out):
    spec = spectra.groupby(["depth", "singular_index"], as_index=False).relative_sigma_mean.mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    for depth, sub in spec.groupby("depth"):
        ax.semilogy(sub.singular_index, sub.relative_sigma_mean.clip(lower=1e-7), label=f"depth {depth}")
    ax.set(xlabel="Singular-value index", ylabel=r"$\sigma_j/\sigma_1$",
           title="Normalized singular spectra of token representations")
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(out / "representation_spectra.png", dpi=160); plt.close(fig)

    rank_mean = ranks.groupby(["depth", "epsilon"], as_index=False).rank_mean.mean()
    fig, ax = plt.subplots(figsize=(8, 5))
    for eps, sub in rank_mean.groupby("epsilon"):
        ax.plot(sub.depth, sub.rank_mean, "o-", label=f"epsilon={eps:g}")
    ax.set(xlabel="Depth (0 = patch embedding)", ylabel="Mean numerical rank",
           title="Rank flow across Transformer depth", xticks=range(5))
    ax.grid(alpha=0.3); ax.legend(); fig.tight_layout()
    fig.savefig(out / "rank_flow.png", dpi=160); plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    qspec = q_singular.groupby("singular_index").relative_sigma.mean()
    qerr = q_errors.groupby("rank").frobenius_relative_error.mean()
    axes[0].semilogy(qspec.index, qspec.values)
    axes[0].set(xlabel="Singular-value index", ylabel=r"$\sigma_j/\sigma_1$", title="First-layer query matrix")
    axes[1].plot(qerr.index, qerr.values, "o-")
    axes[1].set(xlabel="SVD rank", ylabel="Relative Frobenius error", title="Truncated SVD of query matrix")
    for ax in axes: ax.grid(alpha=0.3)
    fig.tight_layout(); fig.savefig(out / "query_svd.png", dpi=160); plt.close(fig)

    order = ["original", "uniform_r8", "uniform_r16", "early_heavy", "late_heavy", "uniform_r24"]
    s = runs[runs.model.isin(order)].groupby("model").agg(
        accuracy=("test_accuracy", "mean"), accuracy_sd=("test_accuracy", "std"),
        params=("parameters", "mean"), infer=("inference_seconds_300", "mean")).reindex(order)
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    axes[0].errorbar(order, s.accuracy, yerr=s.accuracy_sd.fillna(0), fmt="o", capsize=4)
    axes[0].set(ylabel="Test accuracy", title="Quality", ylim=(0, 1.02))
    axes[1].bar(order, s.params / 1000); axes[1].set(ylabel="Parameters, thousands", title="Model size")
    axes[2].bar(order, s.infer * 1000); axes[2].set(ylabel="300-series inference, ms", title="Latency")
    for ax in axes: ax.tick_params(axis="x", labelrotation=45); ax.grid(axis="y", alpha=0.2)
    fig.tight_layout(); fig.savefig(out / "compression_comparison.png", dpi=160); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    for seed, sub in history.groupby("seed"):
        ax.plot(sub.epoch, sub.val_accuracy, label=f"seed {seed}")
    ax.set(xlabel="Epoch", ylabel="Validation accuracy", title="Original Transformer learning curves")
    ax.grid(alpha=0.25); ax.legend(); fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--patience", type=int, default=15)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--timing-repeats", type=int, default=10)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    out = HERE / "results"; out.mkdir(exist_ok=True)
    run_rows, spec_rows, rank_rows, qspec_rows, qerr_rows, history_rows = [], [], [], [], [], []
    for seed in args.seeds:
        data = load_data(seed)
        model, train_seconds, best_epoch, history = train_original(data, seed, device, args)
        history_rows.extend(history)
        xte = data[4]
        original = model_metrics(model, "original", None, seed, data, device, args,
                                 train_seconds, best_epoch)
        run_rows.append(original)
        print(f"seed={seed} original accuracy={original['test_accuracy']:.4f} epoch={best_epoch}", flush=True)
        if seed == args.seeds[0]:
            torch.save({"state_dict": {k:v.cpu() for k,v in model.state_dict().items()},
                        "seed": seed}, HERE / "trained_seed_first.pt")
        _, states = predictions(model, xte, device, collect_states=True)
        if seed == args.seeds[0]:
            np.savez_compressed(out / "representations_seed_first.npz", input_series=xte,
                                **{f"depth_{i}": state for i, state in enumerate(states)})
        spec, rank = analyze_representations(states, seed)
        spec_rows.extend(spec); rank_rows.extend(rank)
        qspec, qerr = q_svd_analysis(model, seed)
        qspec_rows.extend(qspec); qerr_rows.extend(qerr)

        # Isolate W_Q of the first layer at several SVD ranks.
        for rank_value in Q_RANKS:
            if rank_value == 64:
                continue
            variant = compress(model, (rank_value, None, None, None), device, q_only=True)
            row = model_metrics(variant, f"q0_only_r{rank_value}", (rank_value,), seed, data, device, args)
            run_rows.append(row)
        for name, rank_vector in STRATEGIES.items():
            variant = compress(model, rank_vector, device)
            row = model_metrics(variant, name, rank_vector, seed, data, device, args)
            run_rows.append(row)
            print(f"seed={seed} {name} accuracy={row['test_accuracy']:.4f} params={row['parameters']}", flush=True)

    runs = pd.DataFrame(run_rows)
    spectra = pd.DataFrame(spec_rows)
    ranks = pd.DataFrame(rank_rows)
    q_singular = pd.DataFrame(qspec_rows)
    q_errors = pd.DataFrame(qerr_rows)
    history = pd.DataFrame(history_rows)
    for name, frame in [("runs", runs), ("spectra", spectra), ("ranks", ranks),
                        ("query_singular", q_singular), ("query_svd_error", q_errors),
                        ("history", history)]:
        frame.to_csv(out / f"{name}.csv", index=False)
    summary = runs.groupby("model", sort=False).agg(
        test_accuracy_mean=("test_accuracy", "mean"), test_accuracy_std=("test_accuracy", "std"),
        test_macro_f1_mean=("test_macro_f1", "mean"),
        parameters=("parameters", "mean"), parameter_bytes_fp32=("parameter_bytes_fp32", "mean"),
        inference_seconds_300_mean=("inference_seconds_300", "mean"))
    summary.to_csv(out / "summary.csv")
    plots(runs, spectra, ranks, q_singular, q_errors, history, out)
    config = {"args": vars(args), "python": platform.python_version(), "torch": torch.__version__,
              "numpy": np.__version__, "device": str(device),
              "dataset": "UEA ArticularyWordRecognition; official test split",
              "analysis": "per-sample 37x64 token matrices, uncentered SVD, epsilon rank = count(s_j/s_1 > epsilon)",
              "compression": "post-training truncated SVD of attention Q/K/V/out, no fine-tuning",
              "epsilons": EPSILONS, "q_svd_ranks": Q_RANKS, "strategies": STRATEGIES}
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
