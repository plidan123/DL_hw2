"""HW3: frozen MantisV2 features versus a small supervised Transformer.

Run from any directory: python3 hw3_mantis/experiment.py --device mps
The official pretrained weights are downloaded and cached by Hugging Face.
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
from mantis.architecture import MantisV2
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.special import softmax
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent
CHECKPOINT = "paris-noah/MantisV2"
REVISION = "8f6ca35cb54ab14b120618943c6fca5ddf5a76a6"
LAYERS = (0, 2, 5)
TOKENS = ("cls", "mean", "combined")


def sync(device):
    if device.type == "mps":
        torch.mps.synchronize()
    elif device.type == "cuda":
        torch.cuda.synchronize()


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_data(split_seed):
    # Dataset supplied in the EdgeMTSC author's repository, used in HW1 too.
    source = HERE / "data/ArticularyWordRecognition_0.0.npy"
    data = np.load(source, allow_pickle=True).item()
    x_all = np.asarray(data["All_train_data"], np.float32)
    y_all = np.asarray(data["All_train_label"], np.int64)
    x_test = np.asarray(data["test_data"], np.float32)
    y_test = np.asarray(data["test_label"], np.int64)
    train_idx, val_idx = train_test_split(np.arange(len(y_all)), test_size=0.2,
                                         random_state=split_seed, stratify=y_all)
    mean = x_all[train_idx].mean(axis=(0, 2), keepdims=True)
    std = x_all[train_idx].std(axis=(0, 2), keepdims=True).clip(min=1e-6)
    def norm(x):
        return np.ascontiguousarray((x - mean) / std, dtype=np.float32)
    return (norm(x_all[train_idx]), y_all[train_idx], norm(x_all[val_idx]),
            y_all[val_idx], norm(x_test), y_test)


class BaselineTransformer(nn.Module):
    """Patch embedding followed by two randomly initialized attention blocks."""
    def __init__(self, channels=9, classes=25, dim=64):
        super().__init__()
        self.patch = nn.Conv1d(channels, dim, kernel_size=8, stride=4, padding=2)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.zeros(1, 38, dim))
        block = nn.TransformerEncoderLayer(d_model=dim, nhead=4, dim_feedforward=128,
                                           dropout=0.1, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(block, num_layers=2, enable_nested_tensor=False)
        self.head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, classes))
    def forward(self, x):
        patches = self.patch(x).transpose(1, 2)
        seq = torch.cat([self.cls.expand(x.size(0), -1, -1), patches], dim=1)
        seq = seq + self.pos[:, :seq.size(1)]
        return self.head(self.encoder(seq)[:, 0])


def score(y, pred):
    return {"accuracy": accuracy_score(y, pred),
            "macro_f1": f1_score(y, pred, average="macro", zero_division=0)}


def baseline_run(data, split_seed, device, args):
    seed_everything(split_seed)
    xtr, ytr, xva, yva, xte, yte = data
    model = BaselineTransformer(xtr.shape[1], len(np.unique(ytr))).to(device)
    nparams = sum(p.numel() for p in model.parameters())
    loader = DataLoader(TensorDataset(torch.from_numpy(xtr), torch.from_numpy(ytr)),
                        batch_size=args.baseline_batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(split_seed))
    val_x = torch.from_numpy(xva).to(device)
    val_y = torch.from_numpy(yva).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-3)
    best_loss, best_state, best_epoch, stale = float("inf"), None, 0, 0
    history = []
    sync(device); start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = F.cross_entropy(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
        model.eval()
        with torch.inference_mode():
            val_logits = model(val_x)
            val_loss = F.cross_entropy(val_logits, val_y).item()
            val_accuracy = (val_logits.argmax(1) == val_y).float().mean().item()
        history.append({"seed": split_seed, "epoch": epoch,
                        "val_loss": val_loss, "val_accuracy": val_accuracy})
        if val_loss < best_loss - 1e-4:
            best_loss, best_state, best_epoch, stale = val_loss, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            stale += 1
        if stale >= args.patience:
            break
    sync(device); train_seconds = time.perf_counter() - start
    model.load_state_dict(best_state); model.eval()
    with torch.inference_mode():
        val_pred = model(val_x).argmax(1).cpu().numpy()
        test_pred = model(torch.from_numpy(xte).to(device)).argmax(1).cpu().numpy()
    test_x = torch.from_numpy(xte).to(device)
    with torch.inference_mode():
        _ = model(test_x); sync(device)
        start = time.perf_counter()
        for _ in range(args.timing_repeats):
            _ = model(test_x)
        sync(device)
    infer_seconds = (time.perf_counter() - start) / args.timing_repeats
    row = {"model": "Transformer baseline", "seed": split_seed, "layer": np.nan,
           "token": "-", "parameters_total": nparams, "parameters_trainable": nparams,
           "train_seconds": train_seconds, "inference_seconds_300": infer_seconds,
           "best_epoch": best_epoch, "val_log_loss": best_loss,
           **{f"val_{k}": v for k, v in score(yva, val_pred).items()},
           **{f"test_{k}": v for k, v in score(yte, test_pred).items()}}
    return row, history


def load_mantis(device):
    network = MantisV2(device=str(device)).from_pretrained(CHECKPOINT, revision=REVISION)
    network.eval()
    for p in network.parameters():
        p.requires_grad_(False)
    return network


def extract_all(network, x, device, layers=LAYERS, batch_size=16):
    """Use original Mantis modules; return each chosen layer's CLS/mean features.

    Channel-wise independent encoding follows the official MantisTrainer.transform.
    """
    x = F.interpolate(torch.from_numpy(x), size=512, mode="linear", align_corners=False)
    outputs = {(layer, token): [] for layer in layers for token in TOKENS}
    max_layer = max(layers)
    sync(device); start = time.perf_counter()
    with torch.inference_mode():
        for chunk in x.split(batch_size):
            n, channels, length = chunk.shape
            series = chunk.reshape(n * channels, 1, length).to(device)
            embeddings = network.tokgen_unit(series)
            cls = network.transf_unit.cls_token.expand(n * channels, 1, -1)
            state = torch.cat([embeddings, cls], dim=1)[:, None, :, :]
            for idx, block in enumerate(network.transf_unit.transformer.layers):
                state = block(state)
                if idx in layers:
                    state2 = state[:, 0]
                    token_values = {"cls": state2[:, -1], "mean": state2[:, :-1].mean(1)}
                    token_values["combined"] = torch.cat([token_values["cls"], token_values["mean"]], dim=1)
                    for token, feat in token_values.items():
                        outputs[(idx, token)].append(feat.reshape(n, -1).cpu().numpy())
                if idx >= max_layer:
                    break
    sync(device)
    elapsed = time.perf_counter() - start
    return {key: np.concatenate(value, axis=0) for key, value in outputs.items()}, elapsed


def effective_params(network, layer):
    modules = [network.tokgen_unit, network.transf_unit.transformer.layers[:layer+1]]
    return sum(p.numel() for module in modules for p in module.parameters()) + network.transf_unit.cls_token.numel()


def plot_results(runs, probes, history, out):
    order = ["Transformer baseline", "MantisV2 frozen"]
    summary = runs.groupby("model", sort=False).agg(
        test_accuracy_mean=("test_accuracy", "mean"), test_accuracy_std=("test_accuracy", "std"),
        test_macro_f1_mean=("test_macro_f1", "mean"), parameters_total=("parameters_total", "mean"),
        parameters_trainable=("parameters_trainable", "mean"),
        train_seconds_mean=("train_seconds", "mean"),
        inference_seconds_300_mean=("inference_seconds_300", "mean"))
    summary.reindex(order).to_csv(out / "summary.csv")
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    labels = ["Transformer", "MantisV2"]
    s = summary.reindex(order)
    axes[0, 0].bar(labels, s.test_accuracy_mean, yerr=s.test_accuracy_std.fillna(0), capsize=5)
    axes[0, 0].set_ylabel("Test accuracy"); axes[0, 0].set_ylim(0, 1)
    axes[0, 1].bar(labels, s.train_seconds_mean); axes[0, 1].set_ylabel("Train / fit, seconds")
    axes[1, 0].bar(labels, s.parameters_trainable); axes[1, 0].set_ylabel("Trainable parameters")
    axes[1, 1].bar(labels, 1000*s.inference_seconds_300_mean)
    axes[1, 1].set_ylabel("Inference of 300 examples, ms")
    fig.tight_layout(); fig.savefig(out / "comparison.png", dpi=160); plt.close(fig)
    grid = probes.groupby(["layer", "token"], as_index=False)[["val_log_loss", "test_accuracy"]].mean()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for token in TOKENS:
        sub = grid[grid.token == token]
        axes[0].plot(sub.layer, sub.val_log_loss, "o-", label=token)
        axes[1].plot(sub.layer, sub.test_accuracy, "o-", label=token)
    axes[0].set(title="Validation score loss (lower is better)", ylabel="Softmaxed Ridge score loss")
    axes[1].set(title="Test accuracy (diagnostic)", ylabel="Accuracy", ylim=(0.975, 1.005))
    for ax in axes:
        ax.set_xlabel("Transformer layer index")
        ax.set_xticks(LAYERS); ax.grid(alpha=0.25); ax.legend()
    fig.tight_layout(); fig.savefig(out / "layer_token_ablation.png", dpi=160); plt.close(fig)
    fig, ax = plt.subplots(figsize=(8, 4))
    for seed, group in history.groupby("seed"):
        ax.plot(group.epoch, group.val_accuracy, label=f"seed {seed}")
    ax.set(xlabel="Epoch", ylabel="Validation accuracy", title="Baseline learning curves")
    ax.legend(); ax.grid(alpha=0.25); fig.tight_layout()
    fig.savefig(out / "learning_curves.png", dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--patience", type=int, default=12)
    parser.add_argument("--lr", type=float, default=0.001)
    parser.add_argument("--baseline-batch-size", type=int, default=32)
    parser.add_argument("--mantis-batch-size", type=int, default=16)
    parser.add_argument("--timing-repeats", type=int, default=3)
    args = parser.parse_args()
    torch.set_num_threads(4)
    device = torch.device(args.device)
    out = HERE / "results"; out.mkdir(exist_ok=True)
    network = load_mantis(device)
    print(f"Mantis checkpoint: {CHECKPOINT}@{REVISION}; params={sum(p.numel() for p in network.parameters())}", flush=True)
    runs, probes, histories, choices = [], [], [], []
    for seed in args.seeds:
        data = load_data(seed)
        baseline, hist = baseline_run(data, seed, device, args)
        runs.append(baseline); histories.extend(hist)
        print(f"seed={seed} baseline test={baseline['test_accuracy']:.3f} time={baseline['train_seconds']:.1f}s", flush=True)
        xtr, ytr, xva, yva, xte, yte = data
        ztr, ttr = extract_all(network, xtr, device, batch_size=args.mantis_batch_size)
        zva, tva = extract_all(network, xva, device, batch_size=args.mantis_batch_size)
        # Test extraction happens after all probes are fit; no test result chooses a layer or token.
        fitted = {}
        for layer in LAYERS:
            for token in TOKENS:
                key = (layer, token)
                scaler = StandardScaler().fit(ztr[key])
                start = time.perf_counter()
                head = RidgeClassifier(alpha=10.0).fit(scaler.transform(ztr[key]), ytr)
                fit_time = time.perf_counter() - start
                val_z = scaler.transform(zva[key])
                val = score(yva, head.predict(val_z))
                val["log_loss"] = log_loss(yva, softmax(head.decision_function(val_z), axis=1),
                                            labels=head.classes_)
                fitted[key] = (head, scaler, fit_time, val)
        # Accuracy and macro-F1 first; softmaxed ridge score loss breaks saturation ties.
        # Remaining exact ties prefer a shallower layer and combined token.
        selected = max(fitted, key=lambda k: (fitted[k][3]["accuracy"],
                                              fitted[k][3]["macro_f1"], -fitted[k][3]["log_loss"], -k[0],
                                              {"cls": 0, "mean": 1, "combined": 2}[k[1]]))
        zte, tte = extract_all(network, xte, device, batch_size=args.mantis_batch_size)
        for layer in LAYERS:
            for token in TOKENS:
                key = (layer, token)
                head, scaler, fit_time, val = fitted[key]
                test = score(yte, head.predict(scaler.transform(zte[key])))
                probes.append({"seed": seed, "layer": layer, "token": token,
                               "parameters_frozen_effective": effective_params(network, layer),
                               "parameters_trainable": head.coef_.size + head.intercept_.size,
                               "head_fit_seconds": fit_time,
                               **{f"val_{k}": v for k, v in val.items()},
                               **{f"test_{k}": v for k, v in test.items()},
                               "selected_by_validation": key == selected})
        layer, token = selected
        head, scaler, fit_time, val = fitted[selected]
        # Deployment timing: only the selected Mantis layers are executed.
        _, _ = extract_all(network, xte, device, layers=(layer,), batch_size=args.mantis_batch_size)
        times = []
        for _ in range(args.timing_repeats):
            start = time.perf_counter()
            timing_features, _ = extract_all(network, xte, device, layers=(layer,), batch_size=args.mantis_batch_size)
            _ = head.predict(scaler.transform(timing_features[selected]))
            times.append(time.perf_counter() - start)
        chosen_test = next(r for r in probes if r["seed"] == seed and r["layer"] == layer and r["token"] == token)
        model_row = {"model": "MantisV2 frozen", "seed": seed, "layer": layer, "token": token,
                     "parameters_total": sum(p.numel() for p in network.parameters()) + chosen_test["parameters_trainable"],
                     "parameters_effective": effective_params(network, layer) + chosen_test["parameters_trainable"],
                     "parameters_trainable": chosen_test["parameters_trainable"],
                     "train_seconds": ttr + tva + sum(v[2] for v in fitted.values()),
                     "inference_seconds_300": float(np.median(times)),
                     "feature_sweep_test_seconds": tte,
                     "head_fit_seconds": fit_time,
                     **{f"val_{k}": v for k, v in val.items()},
                     "test_accuracy": chosen_test["test_accuracy"],
                     "test_macro_f1": chosen_test["test_macro_f1"]}
        runs.append(model_row)
        choices.append({"seed": seed, "layer": layer, "token": token,
                        "selected_val_accuracy": val["accuracy"],
                        "selected_test_accuracy": chosen_test["test_accuracy"]})
        print(f"seed={seed} Mantis layer={layer} token={token} test={model_row['test_accuracy']:.3f} fit={model_row['train_seconds']:.1f}s infer={model_row['inference_seconds_300']:.2f}s", flush=True)
    run_df, probe_df, history_df = pd.DataFrame(runs), pd.DataFrame(probes), pd.DataFrame(histories)
    run_df.to_csv(out / "runs.csv", index=False)
    probe_df.to_csv(out / "probes.csv", index=False)
    history_df.to_csv(out / "history.csv", index=False)
    pd.DataFrame(choices).to_csv(out / "selected.csv", index=False)
    plot_results(run_df, probe_df, history_df, out)
    config = {"args": vars(args), "checkpoint": CHECKPOINT, "checkpoint_revision": REVISION,
              "source_commit": "23ecfe493830db177546ef159947de7d79a573bd",
              "python": platform.python_version(), "torch": torch.__version__,
              "numpy": np.__version__, "sklearn": __import__("sklearn").__version__,
              "device": str(device), "dataset": "UEA ArticularyWordRecognition",
              "splits": "official test; stratified 80/20 train/validation per seed",
              "input_length": 512, "probe_alpha": 10.0}
    (out / "config.json").write_text(json.dumps(config, indent=2, ensure_ascii=False))
    print(run_df.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
