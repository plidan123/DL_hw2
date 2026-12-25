"""Reproducible EdgeMTSC comparison on UEA ArticularyWordRecognition.

"""

from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import random
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "upstream"))
from model import EdgeMTSC  # noqa: E402 - original author implementation


class BaselineCNN(nn.Module):
    """Ordinary temporal CNN with short 7-step receptive fields."""

    def __init__(self, channels: int, classes: int):
        super().__init__()
        layers = []
        for inp, out in [(channels, 64), (64, 64), (64, 64)]:
            layers += [nn.Conv1d(inp, out, 7, padding=3), nn.BatchNorm1d(out), nn.ReLU()]
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool1d(1), nn.Flatten(), nn.Linear(64, classes))

    def forward(self, x):
        return self.net(x)


class ZeroMix(nn.Module):
    """Removes only EdgeMTSC's explicit cross-channel adjacency projection."""

    def forward(self, x):
        return torch.zeros_like(x)


class SingleScaleDepthwise(nn.Module):
    """One depthwise K=13 branch in place of EdgeMTSC's multiscale LKB."""

    def __init__(self, channels: int, kernel: int = 13):
        super().__init__()
        self.conv = nn.Conv1d(channels, channels, kernel, padding=kernel // 2, groups=channels, bias=False)
        self.bn = nn.BatchNorm1d(channels)

    def forward(self, x):
        return self.bn(self.conv(x)) + x


def make_model(name: str, channels: int, length: int, classes: int):
    if name == "CNN baseline":
        return BaselineCNN(channels, classes)
    model = EdgeMTSC(seq_len=length, in_channels=channels, num_classes=[classes],
                     dropout=0.2, widthwise_kernel_size=13)
    if name == "EdgeMTSC − channel adjacency":
        model.b0.input_adj = ZeroMix()
        model.b1.input_adj = ZeroMix()
    elif name == "EdgeMTSC − multiscale LKB":
        model.b1.width = SingleScaleDepthwise(64)
    elif name != "EdgeMTSC":
        raise ValueError(name)
    return model


def load_data(seed: int = 42):
    src = HERE / "upstream/data/ArticularyWordRecognition/ArticularyWordRecognition_0.0.npy"
    d = np.load(src, allow_pickle=True).item()
    x_all = np.asarray(d["All_train_data"], dtype=np.float32)
    y_all = np.asarray(d["All_train_label"], dtype=np.int64)
    x_test = np.asarray(d["test_data"], dtype=np.float32)
    y_test = np.asarray(d["test_label"], dtype=np.int64)
    idx_train, idx_val = train_test_split(np.arange(len(y_all)), test_size=0.2,
                                           random_state=seed, stratify=y_all)
    # The author's cached data are already standardized. Refit an affine transform
    # on the train fold only, so validation and test share train-fold statistics.
    mu = x_all[idx_train].mean(axis=(0, 2), keepdims=True)
    sigma = x_all[idx_train].std(axis=(0, 2), keepdims=True).clip(min=1e-6)
    normalize = lambda x: (x - mu) / sigma
    return (normalize(x_all[idx_train]), y_all[idx_train],
            normalize(x_all[idx_val]), y_all[idx_val],
            normalize(x_test), y_test)


def evaluate(model, loader, device):
    model.eval()
    pred, truth = [], []
    loss_sum = 0.0
    with torch.inference_mode():
        for xb, yb in loader:
            logits = model(xb.to(device))
            loss_sum += nn.functional.cross_entropy(logits, yb.to(device), reduction="sum").item()
            pred.extend(logits.argmax(1).cpu().tolist())
            truth.extend(yb.tolist())
    return {"loss": loss_sum / len(truth), "accuracy": accuracy_score(truth, pred),
            "macro_f1": f1_score(truth, pred, average="macro", zero_division=0)}


def synchronize(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def infer_time(model, loader, device, repeats=10):
    model.eval()
    with torch.inference_mode():
        for xb, _ in loader:
            model(xb.to(device))
        synchronize(device)
        start = time.perf_counter()
        for _ in range(repeats):
            for xb, _ in loader:
                model(xb.to(device))
        synchronize(device)
    return (time.perf_counter() - start) / repeats


def run_one(name, seed, data, device, args):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    x_train, y_train, x_val, y_val, x_test, y_test = data
    def loader(x, y, shuffle=False):
        gen = torch.Generator().manual_seed(seed)
        return DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
                          batch_size=args.batch_size, shuffle=shuffle, generator=gen, num_workers=0)
    train_loader = loader(x_train, y_train, True)
    val_loader = loader(x_val, y_val)
    test_loader = loader(x_test, y_test)
    model = make_model(name, x_train.shape[1], x_train.shape[2], int(max(y_train.max(), y_test.max()) + 1)).to(device)
    params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    synchronize(device)
    start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in train_loader:
            optim.zero_grad(set_to_none=True)
            loss = nn.functional.cross_entropy(model(xb.to(device)), yb.to(device))
            loss.backward()
            optim.step()
        val = evaluate(model, val_loader, device)
        history.append({"model": name, "seed": seed, "epoch": epoch, **{f"val_{k}": v for k, v in val.items()}})
        if val["loss"] < best_loss - 1e-4:
            best_loss, best_state, best_epoch, stale = val["loss"], copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    synchronize(device)
    train_seconds = time.perf_counter() - start
    model.load_state_dict(best_state)
    val = evaluate(model, val_loader, device)
    test = evaluate(model, test_loader, device)  # test used only after validation selection
    inference_seconds = infer_time(model, test_loader, device)
    merged_seconds = float("nan")
    merged_params = float("nan")
    merge_max_abs_error = float("nan")
    if name == "EdgeMTSC":
        deployed = copy.deepcopy(model).eval()
        deployed.merge(device)
        xb, _ = next(iter(test_loader))
        with torch.inference_mode():
            merge_max_abs_error = (model(xb.to(device)) - deployed(xb.to(device))).abs().max().item()
        merged_seconds = infer_time(deployed, test_loader, device)
        merged_params = sum(p.numel() for p in deployed.parameters())
    row = {"model": name, "seed": seed, "parameters": params, "epochs_run": epoch,
           "best_epoch": best_epoch, "train_seconds": train_seconds,
           "test_inference_seconds_300": inference_seconds,
           "deployed_inference_seconds_300": merged_seconds,
           "deployed_parameters": merged_params,
           "merge_max_abs_error": merge_max_abs_error,
           **{f"val_{k}": v for k, v in val.items()},
           **{f"test_{k}": v for k, v in test.items()}}
    return row, history


def plot_results(df, hist, out):
    order = ["CNN baseline", "EdgeMTSC", "EdgeMTSC − channel adjacency", "EdgeMTSC − multiscale LKB"]
    summary = df.groupby("model", sort=False).agg(
        test_accuracy_mean=("test_accuracy", "mean"), test_accuracy_std=("test_accuracy", "std"),
        test_macro_f1_mean=("test_macro_f1", "mean"), parameters=("parameters", "first"),
        train_seconds_mean=("train_seconds", "mean"),
        test_inference_seconds_300_mean=("test_inference_seconds_300", "mean"),
        deployed_inference_seconds_300_mean=("deployed_inference_seconds_300", "mean"),
        deployed_parameters=("deployed_parameters", "mean"),
        best_epoch_mean=("best_epoch", "mean"))
    summary = summary.reindex(order)
    summary.to_csv(out / "summary.csv")
    labels = ["CNN", "EdgeMTSC", "без связей", "без масштабов"]
    fig, axs = plt.subplots(2, 2, figsize=(13, 9))
    axs[0, 0].errorbar(labels, summary.test_accuracy_mean,
                       yerr=summary.test_accuracy_std.fillna(0), fmt="o", capsize=5, markersize=8)
    axs[0, 0].set_ylabel("Accuracy на тесте")
    axs[0, 0].set_ylim(0.94, 1.0)
    axs[0, 1].bar(labels, summary.train_seconds_mean)
    axs[0, 1].set_ylabel("Время обучения, с")
    axs[1, 0].bar(labels, summary.parameters)
    axs[1, 0].set_ylabel("Обучаемые параметры")
    infer_labels = ["CNN", "EdgeMTSC", "EdgeMTSC после merge", "без связей", "без масштабов"]
    infer_values = [summary.loc["CNN baseline", "test_inference_seconds_300_mean"],
                    summary.loc["EdgeMTSC", "test_inference_seconds_300_mean"],
                    summary.loc["EdgeMTSC", "deployed_inference_seconds_300_mean"],
                    summary.loc["EdgeMTSC − channel adjacency", "test_inference_seconds_300_mean"],
                    summary.loc["EdgeMTSC − multiscale LKB", "test_inference_seconds_300_mean"]]
    axs[1, 1].bar(infer_labels, 1000 * np.array(infer_values))
    axs[1, 1].set_ylabel("Инференс 300 рядов, мс")
    for ax in axs.flat:
        ax.tick_params(axis="x", labelrotation=25)
        ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out / "comparison.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in order:
        subset = hist[hist.model == name]
        curve = subset.groupby("epoch").val_accuracy.mean()
        ax.plot(curve.index, curve.values, label=name)
    ax.set(xlabel="Эпоха", ylabel="Accuracy на валидации", ylim=(0, 1))
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=180)
    plt.close(fig)
    return summary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cpu", choices=["cpu", "mps", "cuda"])
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    out = HERE / "results"
    out.mkdir(exist_ok=True)
    names = ["CNN baseline", "EdgeMTSC", "EdgeMTSC − channel adjacency", "EdgeMTSC − multiscale LKB"]
    rows, histories = [], []
    for seed in args.seeds:
        data = load_data(seed=seed)
        for name in names:
            row, hist = run_one(name, seed, data, device, args)
            rows.append(row)
            histories.extend(hist)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
            pd.DataFrame(histories).to_csv(out / "history.csv", index=False)
    df, hist = pd.DataFrame(rows), pd.DataFrame(histories)
    summary = plot_results(df, hist, out)
    config = vars(args) | {"dataset": "UEA ArticularyWordRecognition", "train_n": 220,
                            "validation_n": 55, "test_n": 300, "channels": 9,
                            "length": 144, "classes": 25,
                            "hardware": platform.platform(), "cpu": platform.processor(),
                            "torch": torch.__version__, "numpy": np.__version__,
                            "upstream_commit": "68859aacd1e9a1353c88c67313a300bd96643074"}
    (out / "config.json").write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8")
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    main()
