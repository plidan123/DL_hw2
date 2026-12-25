"""Forecasting experiment inspired by ChannelTokenFormer (ICLR 2026).

Run: python3 hw2_channeltokenformer/experiment.py --device mps
This is a small, explicit reimplementation of the paper's key ideas, not the
authors' full forecasting system (no FFT patch selection or asynchronous grid).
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
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parent
CHANNELS = ["HUFL", "HULL", "MUFL", "MULL", "LUFL", "LULL", "OT"]
PATCH_LENS = [8, 8, 8, 8, 8, 8, 16]
CONTEXT, HORIZON, STRIDE = 96, 24, 32


def load_data():
    source = ROOT / "upstream/dataset/ETT1_linear.csv"
    df = pd.read_csv(source)
    values = df[CHANNELS].to_numpy(dtype=np.float32)
    n = len(values)
    boundaries = [0, int(n * 0.7), int(n * 0.85), n]
    mean = values[:boundaries[1]].mean(axis=0)
    std = values[:boundaries[1]].std(axis=0).clip(min=1e-6)
    values = (values - mean) / std

    def windows(lo, hi):
        starts = np.arange(lo, hi - CONTEXT - HORIZON + 1, STRIDE)
        x = np.stack([values[s:s + CONTEXT] for s in starts])
        y = np.stack([values[s + CONTEXT:s + CONTEXT + HORIZON] for s in starts])
        return torch.from_numpy(x), torch.from_numpy(y)

    return [windows(boundaries[i], boundaries[i + 1]) for i in range(3)], \
        {"rows": n, "boundaries": boundaries, "mean": mean.tolist(), "std": std.tolist(),
         "window_counts": [len(np.arange(boundaries[i], boundaries[i+1]-CONTEXT-HORIZON+1, STRIDE)) for i in range(3)]}


def last_observed(x, observed):
    # B,L,C -> B,C. All evaluation scenarios preserve some observed history.
    idx = (observed.long() * torch.arange(1, x.shape[1] + 1, device=x.device)[None, :, None]).argmax(dim=1)
    return x.gather(1, idx[:, None, :]).squeeze(1)


class ForecastTransformer(nn.Module):
    """Standard temporal Transformer: each timestamp is one multivariate token."""

    def __init__(self, channels=7, d_model=64):
        super().__init__()
        self.input = nn.Linear(2 * channels, d_model)
        self.pos = nn.Parameter(torch.randn(CONTEXT, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(d_model, 4, dim_feedforward=128,
                                           dropout=0.0, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, 2, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, HORIZON * channels)
        self.channels = channels

    def forward(self, x, observed):
        z = torch.cat([x * observed, observed.float()], dim=-1)
        z = self.encoder(self.input(z) + self.pos[None])
        delta = self.head(z[:, -1]).reshape(-1, HORIZON, self.channels)
        return last_observed(x, observed)[:, None, :] + delta


class MaskedBlock(nn.Module):
    def __init__(self, d_model=64):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, 4, dropout=0.0, batch_first=True)
        self.ln2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(nn.Linear(d_model, 128), nn.GELU(), nn.Linear(128, d_model))

    def forward(self, tokens, structural_mask, padding_mask):
        h = self.ln1(tokens)
        a = self.attn(h, h, h, attn_mask=structural_mask,
                      key_padding_mask=padding_mask, need_weights=False)[0]
        tokens = tokens + a
        return tokens + self.ff(self.ln2(tokens))


class ChannelTokenForecast(nn.Module):
    """Local per-channel patches + read-only channel tokens + masked attention.

    Local tokens see only local tokens in their channel. A channel token sees its
    own local patches and (optionally) other channel tokens. Missing whole patches
    are removed as keys. The same attention weights are used in both ablations.
    """

    def __init__(self, cross_channel=True, d_model=64):
        super().__init__()
        self.cross_channel = cross_channel
        self.projections = nn.ModuleDict({str(p): nn.Linear(p, d_model) for p in set(PATCH_LENS)})
        self.channel_embedding = nn.Parameter(torch.randn(len(CHANNELS), d_model) * 0.02)
        self.summary_embedding = nn.Parameter(torch.randn(len(CHANNELS), d_model) * 0.02)
        self.position_embedding = nn.Parameter(torch.randn(max(CONTEXT // p for p in PATCH_LENS), d_model) * 0.02)
        self.blocks = nn.ModuleList([MaskedBlock(d_model) for _ in range(2)])
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, HORIZON)
        self.register_buffer("attention_mask", self._make_mask(), persistent=False)
        self.summary_indices = self._summary_indices()

    @staticmethod
    def _summary_indices():
        indices = []
        offset = 0
        for p in PATCH_LENS:
            offset += CONTEXT // p
            indices.append(offset)
            offset += 1
        return indices

    def _make_mask(self):
        counts = [CONTEXT // p for p in PATCH_LENS]
        total = sum(v + 1 for v in counts)
        allow = torch.zeros(total, total, dtype=torch.bool)
        offsets = np.cumsum([0] + [v + 1 for v in counts]).tolist()
        summaries = [offsets[c] + counts[c] for c in range(len(counts))]
        for c, count in enumerate(counts):
            lo, summary = offsets[c], summaries[c]
            allow[lo:summary, lo:summary] = True
            allow[summary, lo:summary] = True
            if self.cross_channel:
                for other in range(len(counts)):
                    if other != c:
                        allow[summary, summaries[other]] = True
        return ~allow  # torch MHA: True means forbidden

    def forward(self, x, observed):
        batch, _, _ = x.shape
        pieces, missing = [], []
        for c, p in enumerate(PATCH_LENS):
            patches = x[:, :, c].unfold(1, p, p)
            available = observed[:, :, c].unfold(1, p, p).all(dim=-1)
            emb = self.projections[str(p)](patches * available[:, :, None])
            emb = emb + self.position_embedding[None, :emb.shape[1]] + self.channel_embedding[c]
            summary = (self.summary_embedding[c] + self.channel_embedding[c])[None, None].expand(batch, 1, -1)
            pieces += [emb, summary]
            missing += [~available, torch.zeros(batch, 1, dtype=torch.bool, device=x.device)]
        tokens = torch.cat(pieces, dim=1)
        key_padding = torch.cat(missing, dim=1)
        for block in self.blocks:
            tokens = block(tokens, self.attention_mask, key_padding)
        channel_tokens = self.norm(tokens[:, self.summary_indices])
        delta = self.head(channel_tokens).transpose(1, 2)
        return last_observed(x, observed)[:, None, :] + delta


def build_model(name):
    if name == "Temporal Transformer":
        return ForecastTransformer()
    if name in ("ChannelTokenFormer ideas", "No patch-mask training"):
        return ChannelTokenForecast(cross_channel=True)
    if name == "No cross-channel attention":
        return ChannelTokenForecast(cross_channel=False)
    raise ValueError(name)


def augment_observed(x, seed, probability=0.2):
    # Random patch hiding plus, for half the samples, a missing trailing block
    # in one channel. The first patch is always kept so each channel has context.
    if probability == 0:
        return torch.ones_like(x, dtype=torch.bool)
    observed = torch.ones_like(x, dtype=torch.bool)
    for c, p in enumerate(PATCH_LENS):
        n_patches = CONTEXT // p
        drops = torch.rand(x.shape[0], n_patches - 1, generator=seed) < probability
        observed[:, p:, c] = (~drops).repeat_interleave(p, dim=1)
    block_samples = torch.rand(x.shape[0], generator=seed) < 0.5
    block_channels = torch.randint(len(CHANNELS), (x.shape[0],), generator=seed)
    for b in torch.where(block_samples)[0].tolist():
        observed[b, CONTEXT // 2:, block_channels[b]] = False
    return observed


def scenario_observed(x, scenario):
    observed = torch.ones_like(x, dtype=torch.bool)
    if scenario == "clean":
        pass
    elif scenario == "all_last_half":
        observed[:, CONTEXT // 2:, :] = False
    elif scenario == "random_target_last_half":
        for b in range(x.shape[0]):
            observed[b, CONTEXT // 2:, b % len(CHANNELS)] = False
    else:
        target = {"HUFL_last_half": 0, "HULL_last_half": 1,
                  "OT_last_half": 6}[scenario]
        observed[:, CONTEXT // 2:, target] = False
    return observed


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def measure(model, loader, device, scenario="clean", repeats=0):
    model.eval()
    sq = np.zeros(len(CHANNELS)); ab = np.zeros(len(CHANNELS)); count = 0
    def pass_once(collect=True):
        nonlocal sq, ab, count
        with torch.inference_mode():
            for x, y in loader:
                observed = scenario_observed(x, scenario)
                pred = model(x.to(device), observed.to(device))
                if collect:
                    err = (pred - y.to(device)).float()
                    sq += err.square().sum((0, 1)).cpu().numpy()
                    ab += err.abs().sum((0, 1)).cpu().numpy()
                    count += x.shape[0] * HORIZON
    pass_once()
    latency = float("nan")
    if repeats:
        pass_once(False)  # warmup
        synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            pass_once(False)
        synchronize(device)
        latency = (time.perf_counter() - start) / repeats
    return {"mse": float((sq / count).mean()), "mae": float((ab / count).mean()),
            "channel_mse": (sq / count).tolist(), "seconds": latency}


def run_one(name, seed, splits, device, args):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    def loader(part, shuffle):
        return DataLoader(TensorDataset(*part), batch_size=args.batch_size, shuffle=shuffle,
                          generator=torch.Generator().manual_seed(seed), num_workers=0)
    train, val, test = [loader(part, i == 0) for i, part in enumerate(splits)]
    model = build_model(name).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = torch.Generator().manual_seed(seed + 1000)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    synchronize(device); start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for x, y in train:
            probability = 0 if name == "No patch-mask training" else 0.2
            observed = augment_observed(x, rng, probability)
            optimizer.zero_grad(set_to_none=True)
            pred = model(x.to(device), observed.to(device))
            loss = (pred - y.to(device)).square().mean()
            loss.backward()
            optimizer.step()
        val_metrics = measure(model, val, device)
        val_missing = measure(model, val, device, "random_target_last_half")
        val_score = 0.5 * (val_metrics["mse"] + val_missing["mse"])
        history.append({"model": name, "seed": seed, "epoch": epoch,
                        "val_mse": val_metrics["mse"], "val_missing_mse": val_missing["mse"],
                        "val_selection_score": val_score})
        if val_score < best_loss - 1e-5:
            best_loss, best_epoch, best_state, stale = val_score, epoch, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    synchronize(device); train_seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    results = []
    scenarios = ["clean", "HUFL_last_half", "HULL_last_half", "OT_last_half", "all_last_half"]
    for scenario in scenarios:
        m = measure(model, test, device, scenario, repeats=5 if scenario == "clean" else 0)
        row = {"model": name, "seed": seed, "scenario": scenario, "mse": m["mse"],
               "mae": m["mae"], "parameters": params, "train_seconds": train_seconds,
               "test_inference_seconds": m["seconds"], "best_epoch": best_epoch,
               "epochs_run": epoch, "test_windows": len(test.dataset)}
        for c, value in zip(CHANNELS, m["channel_mse"]):
            row[f"mse_{c}"] = value
        results.append(row)
    return results, history


def summarize(rows, history, out):
    df = pd.DataFrame(rows); hist = pd.DataFrame(history)
    df.to_csv(out / "runs.csv", index=False)
    hist.to_csv(out / "history.csv", index=False)
    clean = df[df.scenario == "clean"]
    summary = clean.groupby("model", sort=False).agg(
        mse_mean=("mse", "mean"), mse_std=("mse", "std"), mae_mean=("mae", "mean"),
        parameters=("parameters", "first"), train_seconds_mean=("train_seconds", "mean"),
        test_inference_seconds_mean=("test_inference_seconds", "mean"),
        best_epoch_mean=("best_epoch", "mean"))
    summary.to_csv(out / "summary.csv")
    missing = df[df.scenario != "clean"].copy()
    missing["target_mse"] = missing.apply(
        lambda r: r["mse_" + r.scenario.split("_")[0]] if r.scenario != "all_last_half" else r.mse, axis=1)
    robustness = missing.groupby(["model", "scenario"], sort=False).agg(
        target_mse_mean=("target_mse", "mean"), target_mse_std=("target_mse", "std"),
        overall_mse_mean=("mse", "mean"))
    robustness.to_csv(out / "robustness.csv")

    order = ["Temporal Transformer", "ChannelTokenFormer ideas",
             "No cross-channel attention", "No patch-mask training"]
    short = ["Transformer", "CTF ideas", "без cross-attn", "без mask train"]
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    summary = summary.reindex(order)
    axs[0, 0].bar(short, summary.mse_mean, yerr=summary.mse_std, capsize=4)
    axs[0, 0].set_ylabel("MSE, чистый тест ↓")
    axs[0, 1].bar(short, summary.parameters)
    axs[0, 1].set_ylabel("Обучаемые параметры")
    axs[1, 0].bar(short, summary.train_seconds_mean)
    axs[1, 0].set_ylabel("Время обучения, с")
    axs[1, 1].bar(short, summary.test_inference_seconds_mean * 1000)
    axs[1, 1].set_ylabel("Инференс всех тестовых окон, мс")
    for ax in axs.flat:
        ax.tick_params(axis="x", rotation=20)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout(); fig.savefig(out / "comparison.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    scenarios = ["HUFL_last_half", "HULL_last_half", "OT_last_half", "all_last_half"]
    x = np.arange(len(scenarios)); width = 0.2
    for j, name in enumerate(order):
        values = [robustness.loc[(name, s), "target_mse_mean"] for s in scenarios]
        ax.bar(x + (j-1.5)*width, values, width, label=short[j])
    ax.set_xticks(x, ["HUFL: −50%", "HULL: −50%", "OT: −50%", "Все: −50%"])
    ax.set_ylabel("MSE пропущенного канала / всех каналов ↓")
    ax.grid(axis="y", alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "missing_blocks.png", dpi=170); plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    for name in order:
        curve = hist[hist.model == name].groupby("epoch").val_mse.mean()
        ax.plot(curve.index, curve.values, label=name)
    ax.set(xlabel="Эпоха", ylabel="MSE на валидации")
    ax.grid(alpha=.25); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(out / "learning_curves.png", dpi=170); plt.close(fig)
    return summary, robustness


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--patience", type=int, default=45)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    torch.set_num_threads(4)
    splits, data_info = load_data()
    device = torch.device(args.device)
    out = ROOT / "results"; out.mkdir(exist_ok=True)
    names = ["Temporal Transformer", "ChannelTokenFormer ideas",
             "No cross-channel attention", "No patch-mask training"]
    rows, history = [], []
    for seed in args.seeds:
        for name in names:
            result, hist = run_one(name, seed, splits, device, args)
            rows.extend(result); history.extend(hist)
            print(json.dumps({k: v for k, v in result[0].items() if not k.startswith("mse_")},
                             ensure_ascii=False), flush=True)
            pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
            pd.DataFrame(history).to_csv(out / "history.csv", index=False)
    summary, robustness = summarize(rows, history, out)
    config = vars(args) | data_info | {"dataset": "ETT1_linear", "channels": CHANNELS,
        "patch_lengths": PATCH_LENS, "context": CONTEXT, "horizon": HORIZON, "stride": STRIDE,
        "validation_selection": "0.5 * clean MSE + 0.5 * random-target-last-half MSE",
        "training_patch_mask_probability": 0.2,
        "training_one_channel_trailing_block_probability": 0.5,
        "hardware": platform.platform(), "torch": torch.__version__, "numpy": np.__version__,
        "upstream_commit": "b1c100effb9c27cd25de07e91de7f9005d18d5e7"}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(), flush=True)
    print(robustness.to_string(), flush=True)


if __name__ == "__main__":
    main()
