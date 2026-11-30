#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Global interval predictor for exact prefix-program equations.

Input per sample:
    program_op, program_value, program_node_count
    affine_a, affine_b
    target_centers, target_mask, nearest_center

The equation is exact:
    f(x) = g(a*x+b)
where g is stored as a prefix expression program containing additive, product,
and composition operators.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random
import re
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, IterableDataset, get_worker_info


ROLE_PAD = 0
ROLE_BOS = 1
ROLE_AFFINE_A = 2
ROLE_AFFINE_B = 3
ROLE_NODE = 4
NUM_ROLES = 5

REQUIRED_KEYS = {
    "program_op", "program_value", "program_node_count",
    "affine_a", "affine_b", "target_centers", "target_mask", "nearest_center",
}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def shard_number(path: str) -> int:
    name = os.path.basename(path)
    match = re.search(r"shard[_-]?(\d+)", name)
    if match:
        return int(match.group(1))
    numbers = re.findall(r"\d+", name)
    return int(numbers[-1]) if numbers else 10**9


def discover_shards(data_dir: str) -> Dict[str, List[str]]:
    data_dir = os.path.abspath(data_dir)
    train = sorted(glob.glob(os.path.join(data_dir, "train_shard*.npz")), key=shard_number)
    val = sorted(glob.glob(os.path.join(data_dir, "val_shard*.npz")), key=shard_number)
    test = sorted(glob.glob(os.path.join(data_dir, "test_shard*.npz")), key=shard_number)
    if train and val and test:
        return {"train": train, "val": val, "test": test}

    files = sorted(glob.glob(os.path.join(data_dir, "*_shard_*.npz")), key=shard_number)
    if len(files) != 20:
        raise RuntimeError(f"Expected named split shards or exactly 20 files, found {len(files)}")
    return {"train": files[:16], "val": files[16:18], "test": files[18:20]}


def verify_keys(path: str) -> Tuple[int, int]:
    with np.load(path, allow_pickle=False) as data:
        missing = REQUIRED_KEYS - set(data.files)
        if missing:
            raise KeyError(f"{path}: missing {sorted(missing)}")
        max_nodes = int(data["program_op"].shape[1])
        max_op = int(np.max(data["program_op"]))
    return max_nodes, max_op + 1


def signed_log_np(values: np.ndarray) -> np.ndarray:
    return np.sign(values) * np.log1p(np.abs(values))


def numeric_features(values: np.ndarray, phase: bool = False) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    output = np.zeros(values.shape + (4,), dtype=np.float32)
    output[..., 0] = signed_log_np(values)
    output[..., 1] = np.sign(values)
    if phase:
        output[..., 2] = np.sin(values)
        output[..., 3] = np.cos(values)
    return output


def tokenize_program_batch(
    program_op: np.ndarray,
    program_value: np.ndarray,
    program_node_count: np.ndarray,
    affine_a: np.ndarray,
    affine_b: np.ndarray,
    mask_affine: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return roles, ops, numeric channels and token mask."""
    program_op = np.asarray(program_op, dtype=np.int64)
    program_value = np.asarray(program_value, dtype=np.float32)
    program_node_count = np.asarray(program_node_count, dtype=np.int64)
    n, max_nodes = program_op.shape
    length = max_nodes + 3

    roles = np.zeros((n, length), dtype=np.int64)
    ops = np.zeros((n, length), dtype=np.int64)
    nums = np.zeros((n, length, 4), dtype=np.float32)
    mask = np.zeros((n, length), dtype=bool)

    roles[:, 0] = ROLE_BOS
    roles[:, 1] = ROLE_AFFINE_A
    roles[:, 2] = ROLE_AFFINE_B
    nums[:, 1, :] = numeric_features(np.asarray(affine_a, dtype=np.float32))
    nums[:, 2, :] = numeric_features(np.asarray(affine_b, dtype=np.float32), phase=True)
    mask[:, :3] = True

    # Leakage-control ablation: remove both affine metadata tokens while
    # preserving sequence length and all program tokens.  The flag is saved in
    # the checkpoint args, so inference automatically uses the same view.
    if mask_affine:
        roles[:, 1:3] = 0
        ops[:, 1:3] = 0
        nums[:, 1:3, :] = 0.0
        mask[:, 1:3] = False

    roles[:, 3:] = ROLE_NODE
    ops[:, 3:] = program_op
    nums[:, 3:, :] = numeric_features(program_value, phase=True)

    positions = np.arange(max_nodes)[None, :]
    active = positions < program_node_count[:, None]
    mask[:, 3:] = active
    roles[:, 3:] *= active.astype(np.int64)
    ops[:, 3:] *= active.astype(np.int64)
    nums[:, 3:, :] *= active[..., None].astype(np.float32)
    return roles, ops, nums, mask


class ProgramIntervalBatchDataset(IterableDataset):
    def __init__(self, files: List[str], batch_size: int, split: str, epoch: int, seed: int, shuffle: bool, mask_affine: bool = False):
        super().__init__()
        self.files = list(files)
        self.batch_size = int(batch_size)
        self.split = split
        self.epoch = int(epoch)
        self.seed = int(seed)
        self.shuffle = bool(shuffle)
        self.mask_affine = bool(mask_affine)

    def __iter__(self):
        worker = get_worker_info()
        worker_id = 0 if worker is None else worker.id
        worker_count = 1 if worker is None else worker.num_workers
        files = self.files[worker_id::worker_count]

        split_offset = {"train": 0, "val": 10_000_000, "test": 20_000_000}[self.split]
        epoch_component = self.epoch if self.split == "train" else 0
        rng = np.random.default_rng(self.seed + split_offset + epoch_component * 1_000_003 + worker_id * 97_409)
        if self.shuffle:
            files = list(files)
            rng.shuffle(files)

        for path in files:
            with np.load(path, allow_pickle=False) as data:
                program_op = np.asarray(data["program_op"], dtype=np.uint8)
                program_value = np.asarray(data["program_value"], dtype=np.float32)
                program_node_count = np.asarray(data["program_node_count"], dtype=np.uint8)
                affine_a = np.asarray(data["affine_a"], dtype=np.float32)
                affine_b = np.asarray(data["affine_b"], dtype=np.float32)
                target_centers = np.asarray(data["target_centers"], dtype=np.int64)
                target_mask = np.asarray(data["target_mask"], dtype=bool)
                nearest_center = np.asarray(data["nearest_center"], dtype=np.int64)

            indices = np.arange(len(affine_a))
            if self.shuffle:
                rng.shuffle(indices)

            for start in range(0, len(indices), self.batch_size):
                idx = indices[start : start + self.batch_size]
                if len(idx) == 0:
                    continue
                roles, ops, nums, token_mask = tokenize_program_batch(
                    program_op[idx], program_value[idx], program_node_count[idx], affine_a[idx], affine_b[idx],
                    mask_affine=self.mask_affine,
                )
                yield {
                    "roles": torch.from_numpy(roles),
                    "ops": torch.from_numpy(ops),
                    "nums": torch.from_numpy(nums),
                    "token_mask": torch.from_numpy(token_mask),
                    "target_centers": torch.from_numpy(target_centers[idx]),
                    "target_mask": torch.from_numpy(target_mask[idx]),
                    "nearest_center": torch.from_numpy(nearest_center[idx]),
                }


def masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.unsqueeze(-1).to(x.dtype)
    return (x * weights).sum(dim=1) / weights.sum(dim=1).clamp_min(1.0)


class ProgramTokenEmbedding(nn.Module):
    def __init__(self, num_ops: int, d_model: int, max_len: int):
        super().__init__()
        self.role = nn.Embedding(NUM_ROLES, d_model)
        self.op = nn.Embedding(num_ops, d_model)
        self.numeric = nn.Sequential(nn.Linear(4, d_model), nn.GELU(), nn.Linear(d_model, d_model))
        self.pos = nn.Parameter(torch.zeros(1, max_len, d_model))
        self.norm = nn.LayerNorm(d_model)
        nn.init.trunc_normal_(self.pos, std=0.02)

    def forward(self, roles, ops, nums):
        hidden = self.role(roles) + self.op(ops) + self.numeric(nums)
        hidden = hidden + self.pos[:, : hidden.size(1)]
        return self.norm(hidden)


class TransformerBackbone(nn.Module):
    def __init__(self, num_ops: int, max_len: int, d_model: int = 160):
        super().__init__()
        self.embed = ProgramTokenEmbedding(num_ops, d_model, max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 4, dropout=0.08,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=4)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, roles, ops, nums, token_mask):
        hidden = self.embed(roles, ops, nums)
        memory = self.norm(self.encoder(hidden, src_key_padding_mask=~token_mask))
        return memory, masked_mean(memory, token_mask)


class RNNBackbone(nn.Module):
    def __init__(self, kind: str, num_ops: int, max_len: int, d_model: int = 160):
        super().__init__()
        self.embed = ProgramTokenEmbedding(num_ops, d_model, max_len)
        recurrent = nn.LSTM if kind == "lstm" else nn.GRU
        self.rnn = recurrent(
            input_size=d_model, hidden_size=112, num_layers=2, dropout=0.08,
            batch_first=True, bidirectional=True,
        )
        self.proj = nn.Linear(224, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, roles, ops, nums, token_mask):
        hidden = self.embed(roles, ops, nums)
        lengths = token_mask.sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(hidden, lengths, batch_first=True, enforce_sorted=False)
        packed_output, _ = self.rnn(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True, total_length=hidden.size(1))
        memory = self.norm(self.proj(output))
        return memory, masked_mean(memory, token_mask)


class HybridBackbone(nn.Module):
    def __init__(self, num_ops: int, max_len: int, d_model: int = 160):
        super().__init__()
        self.embed = ProgramTokenEmbedding(num_ops, d_model, max_len)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 3, dropout=0.08,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=2)
        self.rnn = nn.LSTM(d_model, 112, num_layers=1, batch_first=True, bidirectional=True)
        self.proj = nn.Linear(224, d_model)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, roles, ops, nums, token_mask):
        hidden = self.embed(roles, ops, nums)
        hidden = self.transformer(hidden, src_key_padding_mask=~token_mask)
        lengths = token_mask.sum(dim=1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(hidden, lengths, batch_first=True, enforce_sorted=False)
        packed_output, _ = self.rnn(packed)
        output, _ = nn.utils.rnn.pad_packed_sequence(packed_output, batch_first=True, total_length=hidden.size(1))
        memory = self.norm(self.proj(output))
        return memory, masked_mean(memory, token_mask)


class MLPBackbone(nn.Module):
    def __init__(self, num_ops: int, max_len: int, d_model: int = 160):
        super().__init__()
        self.embed = ProgramTokenEmbedding(num_ops, d_model, max_len)
        self.net = nn.Sequential(
            nn.LayerNorm(d_model * 2), nn.Linear(d_model * 2, 320), nn.GELU(),
            nn.Dropout(0.08), nn.Linear(320, d_model), nn.GELU(),
        )

    def forward(self, roles, ops, nums, token_mask):
        hidden = self.embed(roles, ops, nums)
        mean = masked_mean(hidden, token_mask)
        maximum = hidden.masked_fill(~token_mask.unsqueeze(-1), float("-inf")).amax(dim=1)
        pooled = self.net(torch.cat([mean, maximum], dim=-1))
        return hidden + pooled.unsqueeze(1), pooled


class QueryIntervalHead(nn.Module):
    def __init__(self, d_model: int, top_k: int):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(1, top_k, d_model))
        nn.init.trunc_normal_(self.queries, std=0.02)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=8, dim_feedforward=d_model * 3, dropout=0.08,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=2)
        self.z_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.conf_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 1))
        self.nearest_head = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 160), nn.GELU(), nn.Linear(160, 1))

    def forward(self, memory, pooled, token_mask):
        queries = self.queries.expand(memory.size(0), -1, -1)
        hidden = self.decoder(queries, memory, memory_key_padding_mask=~token_mask)
        return (
            self.z_head(hidden).squeeze(-1),
            self.conf_head(hidden).squeeze(-1),
            self.nearest_head(pooled).squeeze(-1),
        )


class GlobalIntervalModel(nn.Module):
    def __init__(self, backbone_name: str, top_k: int, num_ops: int, max_len: int, d_model: int = 160):
        super().__init__()
        if backbone_name == "transformer":
            self.backbone = TransformerBackbone(num_ops, max_len, d_model)
        elif backbone_name == "lstm":
            self.backbone = RNNBackbone("lstm", num_ops, max_len, d_model)
        elif backbone_name == "gru":
            self.backbone = RNNBackbone("gru", num_ops, max_len, d_model)
        elif backbone_name == "hybrid":
            self.backbone = HybridBackbone(num_ops, max_len, d_model)
        elif backbone_name == "mlp":
            self.backbone = MLPBackbone(num_ops, max_len, d_model)
        else:
            raise ValueError(backbone_name)
        self.head = QueryIntervalHead(d_model, top_k)

    def forward(self, roles, ops, nums, token_mask):
        memory, pooled = self.backbone(roles, ops, nums, token_mask)
        return self.head(memory, pooled, token_mask)


def z_to_center_torch(z: torch.Tensor, scale: float, max_decode: float) -> torch.Tensor:
    z = torch.clamp(z, -20.0, 20.0)
    center = torch.sinh(z) * scale
    return torch.round(torch.clamp(center, -max_decode, max_decode))


def interval_set_loss(
    pred_z, logits, nearest_z, target_centers, target_mask, nearest_center,
    center_scale: float, confidence_tau: float = 0.35, diversity_tau: float = 0.20,
):
    target_z = torch.asinh(target_centers.to(pred_z.dtype) / center_scale)
    distance = torch.abs(pred_z.unsqueeze(-1) - target_z.unsqueeze(1))
    masked_distance = torch.where(target_mask.unsqueeze(1), distance, torch.full_like(distance, 1e6))

    coverage = masked_distance.amin(dim=1)
    coverage_loss = (coverage * target_mask.to(coverage.dtype)).sum() / target_mask.sum().clamp_min(1)
    minimum_prediction_distance = masked_distance.amin(dim=2)
    confidence_probability = torch.softmax(logits, dim=1)
    precision_loss = (confidence_probability * minimum_prediction_distance).sum(dim=1).mean()
    confidence_target = torch.exp(-minimum_prediction_distance.detach() / confidence_tau)
    confidence_loss = F.binary_cross_entropy_with_logits(logits, confidence_target)

    pair_distance = torch.abs(pred_z.unsqueeze(2) - pred_z.unsqueeze(1))
    eye = torch.eye(pred_z.size(1), device=pred_z.device, dtype=torch.bool).unsqueeze(0)
    pair_penalty = torch.exp(-pair_distance / diversity_tau).masked_fill(eye, 0.0)
    diversity_loss = pair_penalty.sum() / (pred_z.size(0) * pred_z.size(1) * max(pred_z.size(1) - 1, 1))

    nearest_target_z = torch.asinh(nearest_center.to(pred_z.dtype) / center_scale)
    nearest_loss = F.smooth_l1_loss(nearest_z, nearest_target_z, beta=0.05)
    loss = coverage_loss + 0.25 * precision_loss + 0.10 * confidence_loss + 0.015 * diversity_loss + 0.50 * nearest_loss
    return loss, {
        "cover": float(coverage_loss.detach()),
        "precision": float(precision_loss.detach()),
        "confidence": float(confidence_loss.detach()),
        "diversity": float(diversity_loss.detach()),
        "nearest": float(nearest_loss.detach()),
    }


def ordered_unique_candidates(centers: torch.Tensor, logits: torch.Tensor, max_k: int) -> List[List[int]]:
    order = logits.argsort(dim=1, descending=True)
    output: List[List[int]] = []
    for row in range(centers.size(0)):
        values = []
        seen = set()
        for column in order[row].tolist():
            center = int(centers[row, column].item())
            if center not in seen:
                seen.add(center)
                values.append(center)
            if len(values) >= max_k:
                break
        output.append(values)
    return output


@torch.no_grad()
def batch_metrics(pred_z, logits, nearest_z, target_centers, target_mask, nearest_center, center_scale, max_decode_center):
    decoded = z_to_center_torch(pred_z, center_scale, max_decode_center)
    candidates = ordered_unique_candidates(decoded, logits, decoded.size(1))
    nearest_decoded = z_to_center_torch(nearest_z, center_scale, max_decode_center).to(torch.int64)

    targets = target_centers.cpu().numpy()
    masks = target_mask.cpu().numpy()
    hits = {1: 0, 3: 0, 5: 0, 10: 0, 25: 0}
    target_hits = 0
    target_total = 0
    minimum_distance = 0.0
    nearest_hits = 0
    nearest_error = 0.0

    for row in range(len(targets)):
        true = [int(value) for value in targets[row][masks[row]]]
        true_set = set(true)
        predicted = candidates[row]
        for k in hits:
            if true_set.intersection(predicted[:k]):
                hits[k] += 1
        predicted25 = set(predicted[:25])
        target_hits += sum(center in predicted25 for center in true_set)
        target_total += len(true_set)
        if predicted and true:
            minimum_distance += min(abs(p - t) for p in predicted[:25] for t in true)
        nearest_prediction = int(nearest_decoded[row].item())
        nearest_target = int(nearest_center[row].item())
        nearest_hits += int(nearest_prediction == nearest_target)
        nearest_error += abs(nearest_prediction - nearest_target)

    total = max(len(targets), 1)
    return {
        "top1_hit": hits[1] / total,
        "top3_hit": hits[3] / total,
        "top5_hit": hits[5] / total,
        "top10_hit": hits[10] / total,
        "top25_hit": hits[25] / total,
        "target_recall25": target_hits / max(target_total, 1),
        "mean_min_center_distance": minimum_distance / total,
        "nearest_interval_hit": nearest_hits / total,
        "nearest_center_mae": nearest_error / total,
        "n": len(targets),
    }


def move_batch(batch, device):
    return {key: value.to(device, non_blocking=True) for key, value in batch.items()}


def make_loader(files, split, epoch, args, device):
    dataset = ProgramIntervalBatchDataset(
        files, args.batch_size, split, epoch, args.seed, split == "train",
        mask_affine=getattr(args, "mask_affine", False),
    )
    return DataLoader(dataset, batch_size=None, num_workers=args.num_workers, pin_memory=device.type == "cuda")


@torch.no_grad()
def evaluate(model, loader, device, args, amp_enabled, amp_dtype):
    model.eval()
    accumulated: Dict[str, float] = {}
    total_n = 0
    for batch in loader:
        batch = move_batch(batch, device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            pred_z, logits, nearest_z = model(batch["roles"], batch["ops"], batch["nums"], batch["token_mask"])
            loss, parts = interval_set_loss(
                pred_z, logits, nearest_z, batch["target_centers"], batch["target_mask"],
                batch["nearest_center"], args.center_scale,
            )
        metrics = batch_metrics(
            pred_z, logits, nearest_z, batch["target_centers"], batch["target_mask"],
            batch["nearest_center"], args.center_scale, args.max_decode_center,
        )
        n = metrics["n"]
        total_n += n
        row = {"loss": float(loss), **parts, **metrics}
        for key, value in row.items():
            if key != "n":
                accumulated[key] = accumulated.get(key, 0.0) + float(value) * n
    if total_n == 0:
        return {"n": 0}
    return dict({key: value / total_n for key, value in accumulated.items()}, n=total_n)


def atomic_torch_save(path: Path, payload: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=str(path.parent))
    os.close(descriptor)
    temporary = Path(temporary_name)
    try:
        torch.save(payload, temporary)
        if temporary.stat().st_size == 0:
            raise RuntimeError(f"Empty temporary checkpoint: {temporary}")
        os.replace(temporary, path)
    except Exception:
        temporary.unlink(missing_ok=True)
        raise


def save_checkpoint(path, model, optimizer, scheduler, epoch, args, metrics):
    atomic_torch_save(path, {
        "schema": "global_interval_program_v1",
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict() if scheduler else None,
        "epoch": epoch,
        "args": vars(args),
        "metrics": metrics,
    })


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", required=True)
    parser.add_argument("--out-dir", default="./runs_global_interval_program")
    parser.add_argument("--model", required=True, choices=["transformer", "lstm", "gru", "hybrid", "mlp"])
    parser.add_argument("--top-k", type=int, default=25)
    parser.add_argument("--center-scale", type=float, default=8.0)
    parser.add_argument("--max-decode-center", type=float, default=64.0)
    parser.add_argument("--d-model", type=int, default=160)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--run-test", action="store_true")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument(
        "--mask-affine", action="store_true",
        help="Remove affine_a/affine_b tokens for the no-affine ablation.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    seed_everything(args.seed)
    shards = discover_shards(args.data_dir)
    for split in ("train", "val", "test"):
        print(f"{split}: {len(shards[split])} shards")
        for path in shards[split]:
            print("  ", os.path.basename(path))

    max_nodes, num_ops = verify_keys(shards["train"][0])

    # The fixed expression grammar uses IDs 0..21.
    # A single shard may not contain every operator.
    num_ops = max(int(num_ops), 22)

    args.max_nodes = max_nodes
    args.num_ops = num_ops
    args.max_len = max_nodes + 3

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_enabled = device.type == "cuda" and not args.no_amp
    bf16_supported = device.type == "cuda" and hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if bf16_supported else torch.float16

    print("Device:", device)
    if device.type == "cuda":
        print("GPU:", torch.cuda.get_device_name(0))
    print("AMP:", amp_enabled, amp_dtype)
    print("Program nodes:", max_nodes)
    print("Program ops:", num_ops)
    print("Top-K:", args.top_k)

    run_name = f"global_interval_program_{args.model}_k{args.top_k}_seed{args.seed}"
    run_dir = Path(args.out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    model = GlobalIntervalModel(args.model, args.top_k, num_ops, args.max_len, args.d_model).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    print(f"Parameters: {parameter_count:,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=max(2, args.patience // 3), min_lr=1e-6,
    )
    scaler_enabled = amp_enabled and amp_dtype == torch.float16
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=scaler_enabled)
    except Exception:
        scaler = torch.cuda.amp.GradScaler(enabled=scaler_enabled)

    start_epoch = 1
    if args.checkpoint:
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        if not args.test_only:
            optimizer.load_state_dict(checkpoint["optimizer_state"])
            if checkpoint.get("scheduler_state"):
                scheduler.load_state_dict(checkpoint["scheduler_state"])
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
        print("Loaded checkpoint:", args.checkpoint)

    if args.test_only:
        metrics = evaluate(model, make_loader(shards["test"], "test", 0, args, device), device, args, amp_enabled, amp_dtype)
        print(json.dumps(metrics, indent=2))
        return

    history = []
    best_score = -float("inf")
    stale = 0

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        started = time.time()
        total_n = 0
        sum_loss = 0.0

        for step, batch in enumerate(make_loader(shards["train"], "train", epoch, args, device), 1):
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
                pred_z, logits, nearest_z = model(batch["roles"], batch["ops"], batch["nums"], batch["token_mask"])
                loss, _ = interval_set_loss(
                    pred_z, logits, nearest_z, batch["target_centers"], batch["target_mask"],
                    batch["nearest_center"], args.center_scale,
                )
            if scaler_enabled:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
                optimizer.step()

            n = batch["roles"].size(0)
            total_n += n
            sum_loss += float(loss.detach()) * n
            if step % 50 == 0:
                print(
                    f"epoch={epoch:03d} step={step:04d} train_loss={sum_loss / max(total_n, 1):.6f} "
                    f"lr={optimizer.param_groups[0]['lr']:.3e}", flush=True,
                )

        validation = evaluate(
            model, make_loader(shards["val"], "val", 0, args, device),
            device, args, amp_enabled, amp_dtype,
        )
        score = (
            float(validation.get("top5_hit", 0.0))
            + 0.25 * float(validation.get("target_recall25", 0.0))
            - 1e-4 * float(validation.get("mean_min_center_distance", 0.0))
        )
        scheduler.step(score)

        row = {
            "epoch": epoch,
            "seconds": time.time() - started,
            "lr": optimizer.param_groups[0]["lr"],
            "train_loss": sum_loss / max(total_n, 1),
            "val_score": score,
            "val": validation,
        }
        history.append(row)
        print("\n" + "=" * 76)
        print(f"EPOCH {epoch:03d}")
        print(json.dumps(row, indent=2))
        print("=" * 76 + "\n")

        save_checkpoint(run_dir / "last.pt", model, optimizer, scheduler, epoch, args, validation)
        if score > best_score + 1e-7:
            best_score = score
            stale = 0
            save_checkpoint(run_dir / "best.pt", model, optimizer, scheduler, epoch, args, validation)
            print(
                f"NEW BEST score={score:.8f} top5={validation.get('top5_hit', 0):.6f} "
                f"top25={validation.get('top25_hit', 0):.6f}"
            )
        else:
            stale += 1
            print(f"No improvement: {stale}/{args.patience}")

        (run_dir / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        if stale >= args.patience:
            print("Early stopping.")
            break

    summary = {
        "schema": "global_interval_program_v1",
        "model": args.model,
        "top_k": args.top_k,
        "parameters": parameter_count,
        "best_score": best_score,
        "epochs_ran": len(history),
        "patience": args.patience,
    }
    if args.run_test:
        checkpoint = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
        model.load_state_dict(checkpoint["model_state"])
        test_metrics = evaluate(
            model, make_loader(shards["test"], "test", 0, args, device),
            device, args, amp_enabled, amp_dtype,
        )
        summary["test"] = test_metrics
        (run_dir / "test_metrics.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        print("TEST")
        print(json.dumps(test_metrics, indent=2))

    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("DONE:", run_dir)


if __name__ == "__main__":
    main()
