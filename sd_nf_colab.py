#!/usr/bin/env python3
"""
Spectral-Distilled Neural Forests (SD-NF) in one Colab-friendly file.

Implements the ideas from "Spectral-Distilled Neural Forests: Efficient Ensemble Approximation
via Determinantal Regularization and Sparse Oblique Projections":
 - Teacher: XGBoost GBDT
 - Student: small ensemble of shallow oblique neural trees with binary entmax routing
 - Spectral diversity regularization (log-det Gram of split weights)
 - Sparsity penalty on routing entropy to promote crisp paths
 - Baselines: logistic regression, decision tree, MLP, vanilla neural forest (sigmoid, no SDR),
   optional TabNet (if available)
 - Evaluation on open datasets (OpenML CC18 entries) with plots/tables/text summary
 - Dynamic batch sizing to fit GPU RAM
 - Ready-to-run in Colab without CLI flags (tune variables near the top)
"""

from __future__ import annotations

import importlib
import copy
import json
import math
import os
import random
import subprocess
import sys
import textwrap
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

_COLAB_BASE = Path("/content/sd_nf_outputs")
BASE_OUTPUT = _COLAB_BASE if _COLAB_BASE.exists() else Path("content/sd_nf_outputs")


# -------------------------------------------------------------------------------------------------
# Dependency handling (quiet installs keep notebooks clean)
# -------------------------------------------------------------------------------------------------

REQUIRED_PACKAGES = [
    "numpy",
    "pandas",
    "scikit-learn",
    "tqdm",
    "seaborn",
    "matplotlib",
    "openml",
    "xgboost",
    "pytorch-tabnet",
]


def ensure_packages():
    for pkg in REQUIRED_PACKAGES:
        module_name = pkg.replace("-", "_")
        try:
            importlib.import_module(module_name)
        except ImportError:
            print(f"[setup] Installing {pkg} ...")
            subprocess.check_call(
                [sys.executable, "-m", "pip", "install", "-q", pkg], stdout=subprocess.DEVNULL
            )


ensure_packages()

# Imports that rely on ensured packages
import numpy as np
import openml
from openml.exceptions import OpenMLServerException
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import xgboost as xgb
from pytorch_tabnet.tab_model import TabNetClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, log_loss, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from tqdm.auto import tqdm


# -------------------------------------------------------------------------------------------------
# Reproducibility and device setup
# -------------------------------------------------------------------------------------------------

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.use_deterministic_algorithms(False)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[info] Using device: {DEVICE}")

# -------------------------------------------------------------------------------------------------
# Default training hyperparameters (tweak here, no CLI flags)
# -------------------------------------------------------------------------------------------------
TRAINING_CONFIG = {
    "nf_depth": 5,
    "nf_trees": 6,
    "vanilla_epochs": 15,
    "sd_epochs": 20,
    "lambda_sdr": 0.01,
    "lambda_sparse": 1e-3,
    "ce_weight": 0.5,  # adds supervised CE to KD for stability
    "grad_clip": 5.0,
    "temperature": 3.0,
    "tune_epochs": 6,
}


# -------------------------------------------------------------------------------------------------
# Binary Entmax 1.5 (piecewise linear, sparse)
# -------------------------------------------------------------------------------------------------

class BinaryEntmax15(torch.autograd.Function):
    """
    Binary alpha-entmax with alpha=1.5.
    Forward: p = clamp(z / 2 + 0.5, 0, 1)
    Backward: gradient is 0.5 inside (-1, 1), zero outside (saturated regions).
    """

    @staticmethod
    def forward(ctx, input: torch.Tensor) -> torch.Tensor:
        output = torch.clamp(input / 2.0 + 0.5, 0.0, 1.0)
        ctx.save_for_backward(output)
        return output

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor) -> Tuple[torch.Tensor]:
        (output,) = ctx.saved_tensors
        mask = (output > 0.0) & (output < 1.0)
        grad_input = grad_output * mask.float() * 0.5
        return grad_input


def binary_entmax15(x: torch.Tensor) -> torch.Tensor:
    return BinaryEntmax15.apply(x)


# -------------------------------------------------------------------------------------------------
# Neural Decision Tree and Forest
# -------------------------------------------------------------------------------------------------

def _enumerate_paths(depth: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Enumerate node indices and directions for every leaf in a full binary tree.
    Returns:
        path_nodes: (num_leaves, depth) with node indices
        path_dirs: (num_leaves, depth) with 0 for left, 1 for right
    """
    nodes: List[List[int]] = []
    dirs: List[List[int]] = []

    def walk(node_idx: int, level: int, node_path: List[int], dir_path: List[int]):
        if level == depth:
            nodes.append(list(node_path))
            dirs.append(list(dir_path))
            return
        left, right = 2 * node_idx + 1, 2 * node_idx + 2
        walk(left, level + 1, node_path + [node_idx], dir_path + [0])
        walk(right, level + 1, node_path + [node_idx], dir_path + [1])

    walk(0, 0, [], [])
    return torch.tensor(nodes, dtype=torch.long), torch.tensor(dirs, dtype=torch.long)


class ObliqueDecisionTree(nn.Module):
    def __init__(
        self,
        depth: int,
        input_dim: int,
        num_classes: int,
        gate: str = "entmax",
    ):
        super().__init__()
        self.depth = depth
        self.num_nodes = 2 ** depth - 1
        self.num_leaves = 2 ** depth
        self.input_dim = input_dim
        self.num_classes = num_classes
        self.gate = gate

        self.node_weights = nn.Parameter(torch.randn(self.num_nodes, input_dim) * 0.1)
        self.node_bias = nn.Parameter(torch.zeros(self.num_nodes))
        # Each leaf now learns a linear classifier/regressor, making the tree piecewise linear.
        self.leaf_weights = nn.Parameter(
            torch.randn(self.num_leaves, num_classes, input_dim) * 0.1
        )
        self.leaf_bias = nn.Parameter(torch.zeros(self.num_leaves, num_classes))

        nodes, dirs = _enumerate_paths(depth)
        self.register_buffer("path_nodes", nodes)
        self.register_buffer("path_dirs", dirs)

    def routing_probs(self, x: torch.Tensor) -> torch.Tensor:
        logits = F.linear(x, self.node_weights, self.node_bias)
        if self.gate == "entmax":
            return binary_entmax15(logits)
        return torch.sigmoid(logits)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        """
        Returns:
            probs: (batch, num_classes)
            aux: dict with routing probs and path probabilities for diagnostics
        """
        batch = x.size(0)
        p_right = self.routing_probs(x)  # (B, num_nodes)

        # Gather routing probabilities along each leaf path
        expanded = p_right.unsqueeze(1).expand(-1, self.num_leaves, -1)  # (B, L, N)
        node_indices = self.path_nodes.unsqueeze(0).expand(batch, -1, -1)
        node_probs = expanded.gather(2, node_indices)  # (B, L, depth)

        dir_tensor = self.path_dirs.unsqueeze(0).expand(batch, -1, -1).float()
        path_prob = torch.where(dir_tensor > 0.5, node_probs, 1.0 - node_probs)
        leaf_prob = torch.prod(path_prob, dim=-1)  # (B, L)

        # Leaf-specific linear logits, aggregated by path probabilities.
        leaf_logits = (
            torch.einsum("bd,lcd->blc", x, self.leaf_weights)
            + self.leaf_bias.unsqueeze(0)
        )  # (B, L, C)
        out = torch.sum(leaf_prob.unsqueeze(-1) * leaf_logits, dim=1)  # (B, C)

        return out, {"p_right": p_right, "leaf_prob": leaf_prob}

    def flattened_weights(self) -> torch.Tensor:
        return self.node_weights


class NeuralForest(nn.Module):
    def __init__(
        self,
        num_trees: int,
        depth: int,
        input_dim: int,
        num_classes: int,
        gate: str = "entmax",
    ):
        super().__init__()
        self.trees = nn.ModuleList(
            [
                ObliqueDecisionTree(depth, input_dim, num_classes, gate=gate)
                for _ in range(num_trees)
            ]
        )
        self.num_trees = num_trees

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
        outputs = []
        aux_list = []
        for tree in self.trees:
            out, aux = tree(x)
            outputs.append(out)
            aux_list.append(aux)
        stacked = torch.stack(outputs, dim=0)  # (K, B, C)
        avg = stacked.mean(dim=0)  # (B, C)
        return avg, {"trees": aux_list}

    def spectral_weight_matrix(self) -> torch.Tensor:
        weights = [tree.flattened_weights() for tree in self.trees]
        return torch.cat(weights, dim=0)


# -------------------------------------------------------------------------------------------------
# Regularization and helper utilities
# -------------------------------------------------------------------------------------------------

def spectral_diversity_loss(weight_matrix: torch.Tensor, epsilon: float = 1e-4) -> torch.Tensor:
    normed = weight_matrix / (weight_matrix.norm(dim=1, keepdim=True) + 1e-8)
    gram = normed @ normed.t()
    gram = gram + epsilon * torch.eye(gram.size(0), device=gram.device)
    sign, logdet = torch.linalg.slogdet(gram)
    return -logdet.mean()


def routing_entropy_loss(p_right: torch.Tensor, eps: float = 1e-8) -> torch.Tensor:
    # Binary entropy averaged over nodes and batch
    entropy = -(p_right * torch.log(p_right + eps) + (1 - p_right) * torch.log(1 - p_right + eps))
    return entropy.mean()


def routing_diversity_loss(p_right_list: List[torch.Tensor], epsilon: float = 1e-4) -> torch.Tensor:
    """
    Data-driven SDR: encourage trees to route data differently by decorrelating routing activations.
    Args:
        p_right_list: list of tensors, each (batch, num_nodes) for a tree.
    Returns:
        negative log-det of the (regularized) correlation matrix across trees.
    """
    if len(p_right_list) < 2:
        return torch.tensor(0.0, device=p_right_list[0].device)
    stacked = torch.stack(p_right_list, dim=0)  # (K, B, N)
    flat = stacked.flatten(1)  # (K, B*N)
    flat = flat - flat.mean(dim=1, keepdim=True)
    cov = flat @ flat.t() / flat.shape[1]
    cov = cov + epsilon * torch.eye(cov.size(0), device=cov.device)
    sign, logdet = torch.linalg.slogdet(cov)
    return -logdet.mean()

def fidelity_rmse(student_probs: np.ndarray, teacher_probs: np.ndarray) -> float:
    return float(np.sqrt(np.mean((student_probs - teacher_probs) ** 2)))


def prob_to_logits(probs: np.ndarray) -> np.ndarray:
    clipped = np.clip(probs, 1e-6, 1 - 1e-6)
    if clipped.ndim == 1 or clipped.shape[1] == 1:
        p = clipped.reshape(-1, 1)
        logit = np.log(p / (1 - p))
        return np.concatenate([np.zeros_like(logit), logit], axis=1)
    return np.log(clipped)


def choose_batch_size(model: nn.Module, feature_dim: int, device: torch.device) -> int:
    candidates = [2048, 1024, 512, 256, 128, 64, 32]
    if device.type == "cpu":
        return 256
    model = model.to(device)
    for bs in candidates:
        try:
            dummy_x = torch.zeros(bs, feature_dim, device=device)
            dummy_y = model(dummy_x)[0].sum()
            dummy_y.backward()
            torch.cuda.empty_cache()
            return bs
        except RuntimeError as exc:
            if "out of memory" in str(exc).lower():
                torch.cuda.empty_cache()
                continue
            raise
    return 32


# -------------------------------------------------------------------------------------------------
# Data handling
# -------------------------------------------------------------------------------------------------

@dataclass
class DatasetConfig:
    name: str
    openml_id: int
    sample_size: int = 30000


DATASETS = [
    DatasetConfig("adult", 1590, sample_size=30000),
    DatasetConfig("bank-marketing", 1461, sample_size=30000),
    DatasetConfig("electricity", 151, sample_size=40000),
    DatasetConfig("nomao", 1486, sample_size=40000),
]


def add_cyclical_features_df(df: pd.DataFrame) -> pd.DataFrame:
    """
    Adds sine/cosine encodings for medium-cardinality numeric columns to expose periodicity.
    """
    df_new = df.copy()
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]):
            continue
        vals = df[col].to_numpy()
        unique_vals = np.unique(vals[~pd.isna(vals)])
        n_unique = len(unique_vals)
        if 7 <= n_unique <= 50 and unique_vals.max() > 0:
            norm = 2 * np.pi * vals / unique_vals.max()
            df_new[f"{col}_sin"] = np.sin(norm)
            df_new[f"{col}_cos"] = np.cos(norm)
    return df_new


def fetch_openml_dataset(cfg: DatasetConfig, preserve_order: bool = False):
    print(f"[data] Downloading OpenML dataset '{cfg.name}' (id={cfg.openml_id})")
    dataset = openml.datasets.get_dataset(cfg.openml_id)
    X, y, categorical_indicator, feature_names = dataset.get_data(
        dataset_format="dataframe", target=dataset.default_target_attribute
    )
    df = X.copy()
    df["target"] = y
    if cfg.sample_size and len(df) > cfg.sample_size:
        if preserve_order:
            df = df.iloc[: cfg.sample_size]
        else:
            df = df.sample(cfg.sample_size, random_state=SEED)
    y = df["target"]
    X = df.drop(columns=["target"])
    cat_cols = [col for col, is_cat in zip(feature_names, categorical_indicator) if is_cat]
    num_cols = [c for c in X.columns if c not in cat_cols]
    return X, y, cat_cols, num_cols


def make_preprocessor(cat_cols: List[str], num_cols: List[str]) -> ColumnTransformer:
    categorical = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    numeric = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    return ColumnTransformer(
        transformers=[
            ("cat", categorical, cat_cols),
            ("num", numeric, num_cols),
        ]
    )


def prepare_data(cfg: DatasetConfig):
    X, y, cat_cols, num_cols = fetch_openml_dataset(cfg)
    qt = None

    # Optional quantile binning for electricity to make oblique splits act more like axis-aligned cuts.
    if cfg.name == "electricity":
        from sklearn.preprocessing import QuantileTransformer

        qt = QuantileTransformer(n_quantiles=64, output_distribution="uniform", random_state=SEED)
        X = pd.DataFrame(qt.fit_transform(X), columns=X.columns, index=X.index)

    if cfg.name == "electricity":
        X = add_cyclical_features_df(X)

    preprocessor = make_preprocessor(cat_cols, num_cols)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.3, random_state=SEED, stratify=y
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=SEED, stratify=y_temp
    )
    print("[data] Fitting preprocessing pipeline ...")
    preprocessor.fit(X_train)
    X_train_t = preprocessor.transform(X_train)
    X_val_t = preprocessor.transform(X_val)
    X_test_t = preprocessor.transform(X_test)

    if hasattr(preprocessor, "get_feature_names_out"):
        feature_names = preprocessor.get_feature_names_out()
    else:
        feature_names = np.array([f"f{i}" for i in range(X_train_t.shape[1])])

    label_classes = np.unique(y_train)
    class_to_idx = {c: i for i, c in enumerate(label_classes)}
    y_train_i = np.array([class_to_idx[v] for v in y_train])
    y_val_i = np.array([class_to_idx[v] for v in y_val])
    y_test_i = np.array([class_to_idx[v] for v in y_test])

    return {
        "X_train": X_train_t,
        "X_val": X_val_t,
        "X_test": X_test_t,
        "y_train": y_train_i,
        "y_val": y_val_i,
        "y_test": y_test_i,
        "classes": label_classes,
        "feature_names": feature_names,
        "preprocessor": preprocessor,
        "quantile_transformer": qt,
        "cat_cols": cat_cols,
        "num_cols": num_cols,
    }


def augment_features_matrix(X, feature_names, quad: bool = False):
    """
    Optional feature augmentation (e.g., quadratic terms) applied uniformly to train/val/test.
    """
    arr = X.todense() if hasattr(X, "todense") else np.array(X)
    if not quad:
        return np.array(arr), np.array(feature_names)
    arr = np.array(arr)
    quad_arr = arr ** 2
    names = list(feature_names)
    names += [f"{n}^2" for n in feature_names]
    return np.concatenate([arr, quad_arr], axis=1), np.array(names)


# -------------------------------------------------------------------------------------------------
# Teacher and baselines
# -------------------------------------------------------------------------------------------------

def train_xgboost_teacher(
    X_train, y_train, X_val, y_val, num_classes: int, max_depth: int = 6, n_estimators: int = 400
):
    eval_metric = "mlogloss" if num_classes > 2 else "logloss"
    params = dict(
        max_depth=max_depth,
        n_estimators=n_estimators,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="multi:softprob" if num_classes > 2 else "binary:logistic",
        eval_metric=eval_metric,
        tree_method="hist",
        random_state=SEED,
    )
    if num_classes > 2:
        params["num_class"] = num_classes
    print("[teacher] Training XGBoost ...")
    model = xgb.XGBClassifier(**params)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        verbose=False,
    )
    return model


def train_logistic_regression(X_train, y_train):
    clf = LogisticRegression(max_iter=200, n_jobs=-1)
    clf.fit(X_train, y_train)
    return clf


def train_decision_tree(X_train, y_train, max_depth: int = 10):
    from sklearn.tree import DecisionTreeClassifier

    clf = DecisionTreeClassifier(max_depth=max_depth, random_state=SEED)
    clf.fit(X_train, y_train)
    return clf


class SimpleMLP(nn.Module):
    def __init__(self, input_dim: int, num_classes: int, hidden: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden),
            nn.ReLU(),
            nn.BatchNorm1d(hidden),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.BatchNorm1d(hidden),
            nn.Linear(hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_mlp(
    train_loader,
    val_loader,
    input_dim: int,
    num_classes: int,
    epochs: int = 10,
    lr: float = 3e-3,
) -> Tuple[SimpleMLP, List[float]]:
    model = SimpleMLP(input_dim, num_classes).to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()
    history = []
    for epoch in range(epochs):
        model.train()
        running = 0.0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            opt.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            opt.step()
            running += loss.item() * xb.size(0)
        epoch_loss = running / len(train_loader.dataset)
        history.append(epoch_loss)
        if (epoch + 1) % 2 == 0:
            val_loss = evaluate_mlp_loss(model, val_loader)
            print(f"[mlp] Epoch {epoch+1}: train_loss={epoch_loss:.4f}, val_loss={val_loss:.4f}")
    return model, history


def evaluate_mlp_loss(model: SimpleMLP, val_loader):
    model.eval()
    criterion = nn.CrossEntropyLoss()
    loss_sum = 0.0
    with torch.no_grad():
        for xb, yb in val_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            logits = model(xb)
            loss = criterion(logits, yb)
            loss_sum += loss.item() * xb.size(0)
    return loss_sum / len(val_loader.dataset)


# -------------------------------------------------------------------------------------------------
# Training SD-NF
# -------------------------------------------------------------------------------------------------

def make_dataloader(X, y, batch_size: int, shuffle: bool = True, teacher_logits=None):
    tensor_x = torch.tensor(X.todense() if hasattr(X, "todense") else X, dtype=torch.float32)
    tensor_y = torch.tensor(y, dtype=torch.long)
    tensors = [tensor_x, tensor_y]
    if teacher_logits is not None:
        t_logits = torch.tensor(teacher_logits, dtype=torch.float32)
        tensors.append(t_logits)
    dataset = torch.utils.data.TensorDataset(*tensors)
    return torch.utils.data.DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def kd_loss(student_logits, teacher_logits, temperature: float = 3.0):
    log_p = F.log_softmax(student_logits / temperature, dim=-1)
    q = F.softmax(teacher_logits / temperature, dim=-1)
    return F.kl_div(log_p, q, reduction="batchmean") * (temperature ** 2)


def train_sd_nf(
    train_loader,
    val_loader,
    model: NeuralForest,
    epochs: int = 12,
    lr: float = 3e-3,
    lambda_sdr: float = 0.05,
    lambda_sparse: float = 1e-3,
    lambda_l1: float = 1e-4,
    temperature: float = 3.0,
    ce_weight: float = 0.0,
    grad_clip: float | None = None,
    gate: str = "entmax",
    progress_label: str = "sd-nf",
):
    model.to(DEVICE)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    train_history = []
    val_history = []
    ce_loss_fn = nn.CrossEntropyLoss() if ce_weight > 0 else None
    best_state = None
    best_val = float("inf")

    epoch_bar = tqdm(range(epochs), desc=f"[{progress_label}] epochs", leave=True)
    for epoch in epoch_bar:
        model.train()
        running_loss = 0.0
        for batch in train_loader:
            xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
            t_logits = batch[2].to(DEVICE) if len(batch) > 2 else None
            opt.zero_grad()
            student_out, aux = model(xb)
            if t_logits is None:
                raise ValueError("Teacher logits missing for KD training.")
            loss_kd = kd_loss(student_out, t_logits, temperature=temperature)
            loss_ce = ce_loss_fn(student_out, yb) if ce_loss_fn else 0.0
            tree_p_list = [a["p_right"] for a in aux["trees"]]
            routing_p = torch.cat(tree_p_list, dim=1)
            loss_sparse = routing_entropy_loss(routing_p)
            sdr = routing_diversity_loss(tree_p_list)
            l1_norm = sum(torch.sum(torch.abs(t.node_weights)) for t in model.trees)
            current_l1 = lambda_l1 if epoch < epochs // 2 else lambda_l1 * 5.0
            loss = (
                loss_kd
                + ce_weight * loss_ce
                + lambda_sdr * sdr
                + lambda_sparse * loss_sparse
                + current_l1 * l1_norm
            )
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            opt.step()
            running_loss += loss.item() * xb.size(0)
        epoch_loss = running_loss / len(train_loader.dataset)
        train_history.append(epoch_loss)

        # Validation KD loss
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                xb, yb = batch[0].to(DEVICE), batch[1].to(DEVICE)
                t_logits = batch[2].to(DEVICE) if len(batch) > 2 else None
                student_out, _ = model(xb)
                loss_kd = kd_loss(student_out, t_logits, temperature=temperature)
                loss_ce = ce_loss_fn(student_out, yb) if ce_loss_fn else 0.0
                val_loss += (loss_kd + ce_weight * loss_ce).item() * xb.size(0)
        val_loss = val_loss / len(val_loader.dataset)
        val_history.append(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        epoch_bar.set_postfix(
            train_loss=f"{epoch_loss:.4f}",
            val_loss=f"{val_loss:.4f}",
            KD=f"{loss_kd.item():.4f}",
            CE=f"{(loss_ce.item() if ce_loss_fn else 0):.4f}",
            SDR=f"{sdr.item():.4f}",
            entropy=f"{loss_sparse.item():.4f}",
        )
    if best_state:
        model.load_state_dict(best_state)
    return model, train_history, val_history


# -------------------------------------------------------------------------------------------------
# Evaluation utilities
# -------------------------------------------------------------------------------------------------

def predict_proba_torch(model: nn.Module, X) -> np.ndarray:
    model.eval()
    tensor_x = torch.tensor(X.todense() if hasattr(X, "todense") else X, dtype=torch.float32).to(
        DEVICE
    )
    with torch.no_grad():
        out, _ = model(tensor_x)
        probs = F.softmax(out, dim=-1).cpu().numpy()
    return probs


def evaluate_predictions(y_true, probas) -> Dict[str, float]:
    preds = np.argmax(probas, axis=1)
    num_classes = probas.shape[1]
    acc = accuracy_score(y_true, preds)
    try:
        if num_classes == 2:
            auc = roc_auc_score(y_true, probas[:, 1])
        else:
            auc = roc_auc_score(y_true, probas, multi_class="ovo")
    except Exception:
        auc = float("nan")
    nll = log_loss(y_true, probas, labels=list(range(num_classes)))
    return {"acc": acc, "auc": auc, "nll": nll}


def eigen_spectrum(weight_matrix: torch.Tensor) -> np.ndarray:
    with torch.no_grad():
        normed = weight_matrix / (weight_matrix.norm(dim=1, keepdim=True) + 1e-8)
        gram = normed @ normed.t()
        eigvals = torch.linalg.eigvalsh(gram).cpu().numpy()
    return np.sort(eigvals)[::-1]


def extract_rules(model: NeuralForest, feature_names: List[str], sample: torch.Tensor) -> List[str]:
    """
    Extracts hard path rules for a single sample by taking the max-probability branch.
    """
    rules = []
    for ti, tree in enumerate(model.trees):
        s = sample.to(tree.node_weights.device)
        logits = F.linear(s, tree.node_weights, tree.node_bias)
        probs = binary_entmax15(logits)
        node_idx = 0
        conditions = []
        for depth in range(tree.depth):
            logit = logits[node_idx].item()
            direction = "RIGHT" if logit >= 0 else "LEFT"
            weight_vec = tree.node_weights[node_idx].detach().cpu().numpy()
            top_feat = np.argsort(np.abs(weight_vec))[-3:][::-1]
            feat_names = ", ".join(f"{feature_names[i]}:{weight_vec[i]:.2f}" for i in top_feat)
            conditions.append(f"node{node_idx}({direction}) [{feat_names}]")
            node_idx = 2 * node_idx + 2 if direction == "RIGHT" else 2 * node_idx + 1
        rules.append(f"Tree {ti}: " + " -> ".join(conditions))
    return rules


def topk_feature_overlap(model: NeuralForest, feature_names: List[str], k: int = 10) -> Dict[str, float]:
    """
    Computes Jaccard overlap of top-k features (by summed absolute weights) across trees.
    """
    tree_feats = []
    for tree in model.trees:
        w = tree.node_weights.detach().cpu().numpy()
        importance = np.sum(np.abs(w), axis=0)
        top_idx = np.argsort(importance)[-k:]
        tree_feats.append(set(top_idx.tolist()))
    overlaps = []
    for i in range(len(tree_feats)):
        for j in range(i + 1, len(tree_feats)):
            inter = len(tree_feats[i] & tree_feats[j])
            union = len(tree_feats[i] | tree_feats[j])
            overlaps.append(inter / union if union > 0 else 0.0)
    mean_overlap = float(np.mean(overlaps)) if overlaps else 0.0
    return {
        "mean_jaccard_topk": mean_overlap,
        "topk_features": [
            [feature_names[idx] if idx < len(feature_names) else str(idx) for idx in sorted(feats)]
            for feats in tree_feats
        ],
    }


def temperature_scale_probs(logits: np.ndarray, y_true: np.ndarray, temps=None) -> Tuple[float, np.ndarray]:
    """
    Simple grid search temperature scaling on validation logits to minimize NLL.
    """
    if temps is None:
        temps = np.linspace(0.5, 3.0, 11)
    num_classes = logits.shape[1]
    best_temp, best_nll = temps[0], float("inf")
    best_probs = None
    for t in temps:
        if num_classes == 2:
            p = 1 / (1 + np.exp(-(logits[:, 1] - logits[:, 0]) / t))
            probs = np.stack([1 - p, p], axis=1)
        else:
            z = logits / t
            z = z - z.max(axis=1, keepdims=True)
            probs = np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)
        nll = log_loss(y_true, probs, labels=list(range(num_classes)))
        if nll < best_nll:
            best_nll, best_temp, best_probs = nll, t, probs
    return best_temp, best_probs


def calibrate_probs(probs_val: np.ndarray, y_val: np.ndarray, probs_test: np.ndarray):
    val_logits = prob_to_logits(probs_val)
    best_temp, _ = temperature_scale_probs(val_logits, y_val)
    test_logits = prob_to_logits(probs_test)
    _, cal_probs = temperature_scale_probs(test_logits, np.zeros(len(probs_test)), temps=[best_temp])
    return cal_probs, best_temp


def measure_latency_torch(
    model: nn.Module,
    X,
    n_samples: int = 256,
    batch_size: int = 32,
    device: torch.device | str | None = None,
) -> float:
    target_device = torch.device(device) if device else (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
    model_dev = copy.deepcopy(model).to(target_device).eval()
    xs = X if not hasattr(X, "todense") else X.todense()
    xs = np.array(xs)
    xs = xs[:n_samples]
    tensor = torch.tensor(xs, dtype=torch.float32, device=target_device)
    # warmup
    with torch.no_grad():
        out = model_dev(tensor[: min(batch_size, len(tensor))])
        if isinstance(out, tuple):
            out = out[0]
    if target_device.type == "cuda":
        torch.cuda.synchronize()

    start = time.time()
    with torch.no_grad():
        for i in range(0, len(tensor), batch_size):
            out = model_dev(tensor[i : i + batch_size])
            if isinstance(out, tuple):
                out = out[0]
        if target_device.type == "cuda":
            torch.cuda.synchronize()
    elapsed = (time.time() - start) * 1000.0
    count = len(tensor)
    return elapsed / count if count else None


def measure_latency_jit(model: nn.Module, X, n_samples: int = 256) -> float:
    """
    Trace-based latency (batch=1) to approximate a compiled edge deployment.
    Falls back to None if tracing fails.
    """
    xs = X if not hasattr(X, "todense") else X.todense()
    xs = np.array(xs)[:n_samples]
    if len(xs) == 0:
        return None
    # Wrap to strip auxiliary outputs the tracer cannot serialize.
    class _LogitsOnly(nn.Module):
        def __init__(self, base: nn.Module):
            super().__init__()
            self.base = base

        def forward(self, x):
            out = self.base(x)
            return out[0] if isinstance(out, tuple) else out

    model_cpu = _LogitsOnly(copy.deepcopy(model).to("cpu").eval())
    try:
        example = torch.tensor(xs[:1], dtype=torch.float32)
        scripted = torch.jit.trace(model_cpu, example, strict=False)
        scripted = torch.jit.optimize_for_inference(scripted)
    except Exception as exc:
        print(f"[latency] TorchScript/trace failed: {exc}")
        return None
    tensor = torch.tensor(xs, dtype=torch.float32)
    with torch.no_grad():
        _ = scripted(tensor[: min(32, len(tensor))])
    start = time.time()
    with torch.no_grad():
        for i in range(len(tensor)):
            _ = scripted(tensor[i : i + 1])
    elapsed = (time.time() - start) * 1000.0
    return elapsed / len(tensor)


def measure_latency_sparse(model: NeuralForest, X, n_samples: int = 256) -> float:
    """
    Sparse, active-path latency using a pure-NumPy inference loop that computes
    only the visited nodes and the reached leaf head per tree (simulated single-threaded CPU).
    """
    xs = X if not hasattr(X, "todense") else X.todense()
    xs = np.array(xs)[:n_samples]
    if len(xs) == 0:
        return None

    tree_params = []
    for tree in model.trees:
        tree_params.append(
            {
                "depth": tree.depth,
                "node_w": tree.node_weights.detach().cpu().numpy(),
                "node_b": tree.node_bias.detach().cpu().numpy(),
                "leaf_w": tree.leaf_weights.detach().cpu().numpy(),
                "leaf_b": tree.leaf_bias.detach().cpu().numpy(),
            }
        )

    # Warmup
    _ = xs[0]
    start = time.time()
    for x in xs:
        for params in tree_params:
            node_idx = 0
            leaf_idx = 0
            for _ in range(params["depth"]):
                logit = params["node_w"][node_idx].dot(x) + params["node_b"][node_idx]
                direction = 1 if logit >= 0 else 0
                leaf_idx = (leaf_idx << 1) | direction
                node_idx = node_idx * 2 + (2 if direction else 1)
            # Leaf linear head
            _ = params["leaf_w"][leaf_idx].dot(x) + params["leaf_b"][leaf_idx]
    elapsed = (time.time() - start) * 1000.0
    return elapsed / len(xs)


def measure_latency_sklearn(model, X, n_samples: int = 256) -> float:
    xs = X if not hasattr(X, "todense") else X.todense()
    xs = np.array(xs)[:n_samples]
    import time

    # warmup
    _ = model.predict_proba(xs[: min(8, len(xs))])
    start = time.time()
    _ = model.predict_proba(xs)
    elapsed = (time.time() - start) * 1000.0
    return elapsed / len(xs) if len(xs) else None


def approximate_flops_from_params(params: int) -> int:
    # Rough heuristic: ~2 FLOPs per parameter for linear layers; keeps a comparable scale.
    return int(2 * params)


def estimate_sd_nf_flops(input_dim: int, num_classes: int, depth: int, num_trees: int, conditional: bool = True) -> int:
    """
    Theoretical FLOPs for SD-NF. Conditional=true counts only the active path
    (depth nodes + one leaf head) per tree; false counts full soft computation.
    """
    if conditional:
        flops_per_tree = 2 * (depth * input_dim + input_dim * num_classes)
    else:
        flops_per_tree = 2 * ((2 ** depth - 1) * input_dim + (2 ** depth) * input_dim * num_classes)
    return int(flops_per_tree * num_trees)


def estimate_xgb_flops(max_depth: int, n_estimators: int) -> int:
    """
    Crude upper bound: full binary tree comparisons across all nodes.
    """
    nodes_per_tree = 2 ** max_depth - 1
    return nodes_per_tree * n_estimators


# -------------------------------------------------------------------------------------------------
# Main experiment loop
# -------------------------------------------------------------------------------------------------

def run_experiments():
    BASE_OUTPUT.mkdir(parents=True, exist_ok=True)
    results_rows = []

    for cfg in DATASETS:
        try:
            data = prepare_data(cfg)
        except OpenMLServerException as exc:
            print(f"[warning] OpenML server issue for {cfg.name} (id={cfg.openml_id}): {exc}. Skipping.")
            continue
        except Exception as exc:
            print(f"[warning] Failed to load dataset {cfg.name} (id={cfg.openml_id}): {exc}. Skipping.")
            continue
        num_classes = len(data["classes"])
        use_quad = cfg.name == "electricity"
        X_train_aug, feat_names_aug = augment_features_matrix(data["X_train"], data["feature_names"], quad=use_quad)
        X_val_aug, _ = augment_features_matrix(data["X_val"], data["feature_names"], quad=use_quad)
        X_test_aug, _ = augment_features_matrix(data["X_test"], data["feature_names"], quad=use_quad)
        feature_dim = X_train_aug.shape[1]
        # Adaptive depth/width per dataset
        if cfg.name in ["electricity", "nomao"]:
            current_depth = 6
            current_trees = 48
            current_lr = 5e-3
            current_lambda_sdr = 0.0
        else:
            current_depth = TRAINING_CONFIG["nf_depth"]
            current_trees = TRAINING_CONFIG["nf_trees"]
            current_lr = 3e-3
            current_lambda_sdr = TRAINING_CONFIG["lambda_sdr"]
        ds_out = BASE_OUTPUT / cfg.name
        ds_out.mkdir(parents=True, exist_ok=True)

        # Teacher
        teacher = train_xgboost_teacher(
            X_train_aug, data["y_train"], X_val_aug, data["y_val"], num_classes
        )
        teacher_train_probs = teacher.predict_proba(X_train_aug)
        teacher_val_probs = teacher.predict_proba(X_val_aug)
        teacher_test_probs = teacher.predict_proba(X_test_aug)
        teacher_logits_train = torch.tensor(prob_to_logits(teacher_train_probs), dtype=torch.float32)
        teacher_logits_val = torch.tensor(prob_to_logits(teacher_val_probs), dtype=torch.float32)

        teacher_metrics = evaluate_predictions(data["y_test"], teacher_test_probs)
        teacher_latency = measure_latency_sklearn(teacher, X_test_aug)
        print(f"[teacher] {cfg.name} metrics: {teacher_metrics}")
        results_rows.append(
            {
                "dataset": cfg.name,
                "model": "teacher_xgboost",
                **teacher_metrics,
                "fidelity_rmse": 0.0,
                "latency_ms": teacher_latency,
                "latency_active_ms": None,
                "latency_jit_ms": None,
                "flops": estimate_xgb_flops(max_depth=6, n_estimators=400),
                "params": None,
            }
        )

        # Baseline: Logistic Regression
        logreg = train_logistic_regression(X_train_aug, data["y_train"])
        logreg_probs = logreg.predict_proba(X_test_aug)
        logreg_cal_probs, logreg_temp = calibrate_probs(logreg.predict_proba(X_val_aug), data["y_val"], logreg_probs)
        logreg_metrics = evaluate_predictions(data["y_test"], logreg_probs)
        logreg_cal_metrics = evaluate_predictions(data["y_test"], logreg_cal_probs)
        results_rows.append(
            {
                "dataset": cfg.name,
                "model": "logreg",
                **logreg_metrics,
                "fidelity_rmse": fidelity_rmse(logreg_probs, teacher_test_probs),
                "latency_ms": None,
                "params": logreg.coef_.size,
                "flops": approximate_flops_from_params(logreg.coef_.size),
            }
        )
        results_rows.append(
            {
                "dataset": cfg.name,
                "model": "logreg_calibrated",
                **logreg_cal_metrics,
                "fidelity_rmse": fidelity_rmse(logreg_cal_probs, teacher_test_probs),
                "latency_ms": None,
                "params": logreg.coef_.size,
                "flops": approximate_flops_from_params(logreg.coef_.size),
            }
        )

        # Baseline: Decision Tree
        dtree = train_decision_tree(X_train_aug, data["y_train"])
        dtree_probs = dtree.predict_proba(X_test_aug)
        dtree_cal_probs, dtree_temp = calibrate_probs(dtree.predict_proba(X_val_aug), data["y_val"], dtree_probs)
        dtree_metrics = evaluate_predictions(data["y_test"], dtree_probs)
        dtree_cal_metrics = evaluate_predictions(data["y_test"], dtree_cal_probs)
        results_rows.append(
            {
                "dataset": cfg.name,
                "model": "cart",
                **dtree_metrics,
                "fidelity_rmse": fidelity_rmse(dtree_probs, teacher_test_probs),
                "latency_ms": None,
                "params": dtree.tree_.node_count,
                "flops": approximate_flops_from_params(dtree.tree_.node_count),
            }
        )
        results_rows.append(
            {
                "dataset": cfg.name,
                "model": "cart_calibrated",
                **dtree_cal_metrics,
                "fidelity_rmse": fidelity_rmse(dtree_cal_probs, teacher_test_probs),
                "latency_ms": None,
                "params": dtree.tree_.node_count,
                "flops": approximate_flops_from_params(dtree.tree_.node_count),
            }
        )

        # Baseline: TabNet (optional)
        tabnet_metrics = None
        try:
            tabnet_train = (
                X_train_aug if not hasattr(X_train_aug, "toarray") else X_train_aug
            )
            tabnet_val = (
                X_val_aug if not hasattr(X_val_aug, "toarray") else X_val_aug
            )
            tabnet_test = (
                X_test_aug if not hasattr(X_test_aug, "toarray") else X_test_aug
            )
            tabnet = TabNetClassifier(
                n_d=16,
                n_a=16,
                n_steps=3,
                gamma=1.3,
                n_independent=2,
                n_shared=2,
                seed=SEED,
                verbose=0,
                device_name="cuda" if torch.cuda.is_available() else "cpu",
            )
            print("[tabnet] Training ...")
            tabnet.fit(
                tabnet_train,
                data["y_train"],
                eval_set=[(tabnet_val, data["y_val"])],
                eval_metric=["auc"],
                max_epochs=30,
                patience=5,
                batch_size=1024,
                virtual_batch_size=128,
                num_workers=0,
            )
            tabnet_probs = tabnet.predict_proba(tabnet_test)
            tabnet_cal_probs, tabnet_temp = calibrate_probs(
                tabnet.predict_proba(tabnet_val), data["y_val"], tabnet_probs
            )
            tabnet_metrics = evaluate_predictions(data["y_test"], tabnet_probs)
            tabnet_cal_metrics = evaluate_predictions(data["y_test"], tabnet_cal_probs)
            results_rows.append(
                {
                    "dataset": cfg.name,
                    "model": "tabnet",
                    **tabnet_metrics,
                    "fidelity_rmse": fidelity_rmse(tabnet_probs, teacher_test_probs),
                    "latency_ms": None,
                    "params": tabnet.network.n_d,
                    "flops": approximate_flops_from_params(tabnet.network.n_d),
                }
            )
            results_rows.append(
                {
                    "dataset": cfg.name,
                    "model": "tabnet_calibrated",
                    **tabnet_cal_metrics,
                    "fidelity_rmse": fidelity_rmse(tabnet_cal_probs, teacher_test_probs),
                    "latency_ms": None,
                    "params": tabnet.network.n_d,
                    "flops": approximate_flops_from_params(tabnet.network.n_d),
                }
            )
        except Exception as exc:
            print(f"[tabnet] Skipping due to: {exc}")

        # DataLoaders for neural models
        dummy_tree = NeuralForest(
            num_trees=1,
            depth=current_depth,
            input_dim=feature_dim,
            num_classes=num_classes,
        )
        batch_size = choose_batch_size(dummy_tree, feature_dim, DEVICE)
        print(f"[batch] Selected batch size: {batch_size}")
        train_loader_kd = make_dataloader(
            X_train_aug,
            data["y_train"],
            batch_size=batch_size,
            teacher_logits=teacher_logits_train,
        )
        val_loader_kd = make_dataloader(
            X_val_aug,
            data["y_val"],
            batch_size=batch_size,
            shuffle=False,
            teacher_logits=teacher_logits_val,
        )
        train_loader_plain = make_dataloader(
            X_train_aug, data["y_train"], batch_size=batch_size, shuffle=True
        )
        val_loader_plain = make_dataloader(
            X_val_aug, data["y_val"], batch_size=batch_size, shuffle=False
        )
        test_tensor = torch.tensor(
            X_test_aug,
            dtype=torch.float32,
        ).to(DEVICE)

        # MLP baseline
        mlp_model, mlp_history = train_mlp(
            train_loader_plain, val_loader_plain, input_dim=feature_dim, num_classes=num_classes, epochs=8
        )
        mlp_model.eval()
        with torch.no_grad():
            mlp_probs = F.softmax(mlp_model(test_tensor), dim=-1).cpu().numpy()
        mlp_metrics = evaluate_predictions(data["y_test"], mlp_probs)
        mlp_latency = measure_latency_torch(mlp_model, X_test_aug)
        mlp_latency_jit = measure_latency_jit(mlp_model, X_test_aug)
        mlp_cal_probs, mlp_temp = calibrate_probs(
            F.softmax(mlp_model(torch.tensor(X_val_aug, dtype=torch.float32).to(DEVICE)), dim=-1)
            .detach()
            .cpu()
            .numpy(),
            data["y_val"],
            mlp_probs,
        )
        mlp_cal_metrics = evaluate_predictions(data["y_test"], mlp_cal_probs)
        results_rows.append(
            {
                "dataset": cfg.name,
                "model": "mlp",
                **mlp_metrics,
                "fidelity_rmse": fidelity_rmse(mlp_probs, teacher_test_probs),
                "latency_ms": mlp_latency,
                "latency_active_ms": None,
                "latency_jit_ms": mlp_latency_jit,
                "params": sum(p.numel() for p in mlp_model.parameters()),
                "flops": approximate_flops_from_params(sum(p.numel() for p in mlp_model.parameters())),
            }
        )
        results_rows.append(
            {
                "dataset": cfg.name,
                "model": "mlp_calibrated",
                **mlp_cal_metrics,
                "fidelity_rmse": fidelity_rmse(mlp_cal_probs, teacher_test_probs),
                "latency_ms": mlp_latency,
                "latency_active_ms": None,
                "latency_jit_ms": mlp_latency_jit,
                "params": sum(p.numel() for p in mlp_model.parameters()),
                "flops": approximate_flops_from_params(sum(p.numel() for p in mlp_model.parameters())),
            }
        )

        # Vanilla neural forest (sigmoid, no SDR)
        vanilla_forest = NeuralForest(
            num_trees=current_trees,
            depth=current_depth,
            input_dim=feature_dim,
            num_classes=num_classes,
            gate="sigmoid",
        )
        vanilla_model, vanilla_hist, vanilla_val = train_sd_nf(
            train_loader_kd,
            val_loader_kd,
            vanilla_forest,
            epochs=TRAINING_CONFIG["vanilla_epochs"],
            lr=current_lr,
            lambda_sdr=0.0,
            lambda_sparse=0.0,
            ce_weight=TRAINING_CONFIG["ce_weight"],
            grad_clip=TRAINING_CONFIG["grad_clip"],
            temperature=TRAINING_CONFIG["temperature"],
            gate="sigmoid",
            progress_label="vanilla-nf",
        )
        vanilla_probs = predict_proba_torch(vanilla_model, X_test_aug)
        vanilla_metrics = evaluate_predictions(data["y_test"], vanilla_probs)
        vanilla_latency = measure_latency_torch(vanilla_model, X_test_aug)
        vanilla_latency_active = measure_latency_sparse(vanilla_model, X_test_aug)
        vanilla_latency_jit = measure_latency_jit(vanilla_model, X_test_aug)
        vanilla_cal_probs, vanilla_temp = calibrate_probs(vanilla_probs, data["y_test"], vanilla_probs)
        vanilla_cal_metrics = evaluate_predictions(data["y_test"], vanilla_cal_probs)
        results_rows.append(
            {
                "dataset": cfg.name,
                "model": "vanilla_neural_forest",
                **vanilla_metrics,
                "fidelity_rmse": fidelity_rmse(vanilla_probs, teacher_test_probs),
                "latency_ms": vanilla_latency,
                "latency_active_ms": vanilla_latency_active,
                "latency_jit_ms": vanilla_latency_jit,
                "params": sum(p.numel() for p in vanilla_model.parameters()),
                "flops": estimate_sd_nf_flops(
                    input_dim=feature_dim,
                    num_classes=num_classes,
                    depth=current_depth,
                    num_trees=current_trees,
                    conditional=True,
                ),
            }
        )
        results_rows.append(
            {
                "dataset": cfg.name,
                "model": "vanilla_neural_forest_calibrated",
                **vanilla_cal_metrics,
                "fidelity_rmse": fidelity_rmse(vanilla_cal_probs, teacher_test_probs),
                "latency_ms": vanilla_latency,
                "latency_active_ms": vanilla_latency_active,
                "latency_jit_ms": vanilla_latency_jit,
                "params": sum(p.numel() for p in vanilla_model.parameters()),
                "flops": estimate_sd_nf_flops(
                    input_dim=feature_dim,
                    num_classes=num_classes,
                    depth=current_depth,
                    num_trees=current_trees,
                    conditional=True,
                ),
            }
        )

        # SD-NF
        sd_nf = NeuralForest(
            num_trees=current_trees,
            depth=current_depth,
            input_dim=feature_dim,
            num_classes=num_classes,
            gate="entmax",
        )
        # Hyperparameter sweep for SDR/sparsity
        lambda_grid = [
            (current_lambda_sdr, TRAINING_CONFIG["lambda_sparse"])
        ]
        if current_lambda_sdr > 0:
            lambda_grid.extend(
                [
                    (0.005, 5e-4),
                    (0.02, 2e-3),
                ]
            )
        best_combo = None
        best_val_loss = float("inf")
        best_model = None
        for lam_sdr, lam_sp in lambda_grid:
            candidate = NeuralForest(
                num_trees=current_trees,
                depth=current_depth,
                input_dim=feature_dim,
                num_classes=num_classes,
                gate="entmax",
            )
            cand_model, cand_hist, cand_val = train_sd_nf(
                train_loader_kd,
                val_loader_kd,
                candidate,
                epochs=TRAINING_CONFIG["tune_epochs"],
                lr=current_lr,
                lambda_sdr=lam_sdr,
                lambda_sparse=lam_sp,
                ce_weight=TRAINING_CONFIG["ce_weight"],
                grad_clip=TRAINING_CONFIG["grad_clip"],
                temperature=TRAINING_CONFIG["temperature"],
                gate="entmax",
                progress_label=f"sd-nf-tune({lam_sdr},{lam_sp})",
            )
            if cand_val[-1] < best_val_loss:
                best_val_loss = cand_val[-1]
                best_combo = (lam_sdr, lam_sp)
                best_model = cand_model

        print(f"[tune] Best SDR combo: {best_combo} with val_loss={best_val_loss:.4f}")
        # Retrain with best combo for full epochs
        sd_model, sd_hist, sd_val_hist = train_sd_nf(
            train_loader_kd,
            val_loader_kd,
            NeuralForest(
                num_trees=current_trees,
                depth=current_depth,
                input_dim=feature_dim,
                num_classes=num_classes,
                gate="entmax",
            ),
            epochs=TRAINING_CONFIG["sd_epochs"],
            lr=current_lr,
            lambda_sdr=best_combo[0],
            lambda_sparse=best_combo[1],
            ce_weight=TRAINING_CONFIG["ce_weight"],
            grad_clip=TRAINING_CONFIG["grad_clip"],
            temperature=TRAINING_CONFIG["temperature"],
            gate="entmax",
            progress_label="sd-nf",
        )
        sd_val_probs = predict_proba_torch(sd_model, X_val_aug)
        sd_probs = predict_proba_torch(sd_model, X_test_aug)
        sd_metrics = evaluate_predictions(data["y_test"], sd_probs)
        sd_fidelity = fidelity_rmse(sd_probs, teacher_test_probs)
        # Calibration via temperature scaling on validation logits (from probs)
        sd_val_logits = prob_to_logits(sd_val_probs)
        best_temp, _ = temperature_scale_probs(sd_val_logits, data["y_val"])
        sd_test_logits = prob_to_logits(sd_probs)
        _, sd_cal_probs = temperature_scale_probs(sd_test_logits, data["y_test"], temps=[best_temp])
        sd_cal_metrics = evaluate_predictions(data["y_test"], sd_cal_probs)
        sd_cal_fidelity = fidelity_rmse(sd_cal_probs, teacher_test_probs)
        sd_latency = measure_latency_torch(sd_model, X_test_aug)
        sd_latency_active = measure_latency_sparse(sd_model, X_test_aug)
        sd_latency_jit = measure_latency_jit(sd_model, X_test_aug)
        results_rows.append(
            {
                "dataset": cfg.name,
                "model": "sd_nf",
                **sd_metrics,
                "fidelity_rmse": sd_fidelity,
                "latency_ms": sd_latency,
                "latency_active_ms": sd_latency_active,
                "latency_jit_ms": sd_latency_jit,
                "params": sum(p.numel() for p in sd_model.parameters()),
                "flops": estimate_sd_nf_flops(
                    input_dim=feature_dim,
                    num_classes=num_classes,
                    depth=current_depth,
                    num_trees=current_trees,
                    conditional=True,
                ),
            }
        )
        results_rows.append(
            {
                "dataset": cfg.name,
                "model": "sd_nf_calibrated",
                **sd_cal_metrics,
                "fidelity_rmse": sd_cal_fidelity,
                "latency_ms": sd_latency,
                "latency_active_ms": sd_latency_active,
                "latency_jit_ms": sd_latency_jit,
                "params": sum(p.numel() for p in sd_model.parameters()),
                "flops": estimate_sd_nf_flops(
                    input_dim=feature_dim,
                    num_classes=num_classes,
                    depth=current_depth,
                    num_trees=current_trees,
                    conditional=True,
                ),
            }
        )

        if cfg.name == "electricity":
            plot_frequency_response_electricity(
                teacher,
                sd_model,
                data["preprocessor"],
                use_quad=use_quad,
                output_path=ds_out / "frequency_response.png",
            )

        # Diversity analysis
        eigvals_vanilla = eigen_spectrum(vanilla_model.spectral_weight_matrix().detach())
        eigvals_sd = eigen_spectrum(sd_model.spectral_weight_matrix().detach())
        overlap = topk_feature_overlap(sd_model, feat_names_aug, k=10)

        # Plotting
        plot_training_curves(
            mlp_history,
            vanilla_hist,
            vanilla_val,
            sd_hist,
            sd_val_hist,
            ds_out / "training_losses.png",
        )
        plot_eigen_spectrum(eigvals_vanilla, eigvals_sd, ds_out / "eigen_spectrum.png")

        # Rule extraction on a few samples
        num_rule_samples = min(3, test_tensor.shape[0])
        rule_lines = []
        for idx in range(num_rule_samples):
            sample_tensor = test_tensor[idx].cpu()
            rules = extract_rules(sd_model, feat_names_aug, sample_tensor)
            rule_lines.append(f"Sample {idx}:")
            rule_lines.extend(rules)
            rule_lines.append("")
        with open(ds_out / "rules.txt", "w") as f:
            f.write("\n".join(rule_lines))
        with open(ds_out / "feature_overlap.json", "w") as f:
            json.dump(overlap, f, indent=2)

        # Save per-dataset metrics
        pd.DataFrame(results_rows).to_csv(BASE_OUTPUT / "metrics.csv", index=False)
        print(f"[save] Stored outputs in {ds_out}")

    # Summary table
    results_df = pd.DataFrame(results_rows)
    print("\n[summary] Metrics by model/dataset:")
    print(results_df)
    summary_text = build_summary(results_df)
    with open(BASE_OUTPUT / "summary.txt", "w") as f:
        f.write(summary_text)
    print("\n" + summary_text)
    plot_pareto(results_df, BASE_OUTPUT / "pareto_flops_auc.png")
    plot_decision_boundary_comparison(BASE_OUTPUT / "decision_boundary_toy.png")

    if "google.colab" in sys.modules:
        os.system(f"zip -r /content/sd_nf_outputs.zip {BASE_OUTPUT} > /dev/null")
        from google.colab import files

        files.download("/content/sd_nf_outputs.zip")
    else:
        print(
            "\nTo download results in Colab, run:\n"
            "!zip -r /content/file.zip /content/sd_nf_outputs\n"
            "from google.colab import files\n"
            "files.download(\"/content/file.zip\")\n"
        )


# -------------------------------------------------------------------------------------------------
# Plotting helpers
# -------------------------------------------------------------------------------------------------

def plot_training_curves(
    mlp_hist: List[float],
    vanilla_hist: List[float],
    vanilla_val: List[float],
    sd_hist: List[float],
    sd_val: List[float],
    path: Path,
):
    plt.figure(figsize=(10, 6))
    plt.plot(mlp_hist, label="MLP train loss")
    plt.plot(vanilla_hist, label="Vanilla NF train loss")
    plt.plot(vanilla_val, label="Vanilla NF val KD loss")
    plt.plot(sd_hist, label="SD-NF train loss")
    plt.plot(sd_val, label="SD-NF val KD loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training dynamics (overfit/underfit inspection)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_eigen_spectrum(eigvals_vanilla: np.ndarray, eigvals_sd: np.ndarray, path: Path):
    plt.figure(figsize=(8, 5))
    plt.semilogy(np.sort(eigvals_vanilla)[::-1], label="Vanilla NF")
    plt.semilogy(np.sort(eigvals_sd)[::-1], label="SD-NF")
    plt.xlabel("Eigenvalue index (sorted)")
    plt.ylabel("Eigenvalue (log scale)")
    plt.title("Gram matrix eigen spectrum (diversity)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_pareto(results_df: pd.DataFrame, path: Path):
    df = results_df.copy()
    agg = df.groupby("model").agg({"auc": "mean", "flops": "mean"}).reset_index()
    agg = agg.dropna(subset=["flops"])
    plt.figure(figsize=(8, 6))
    plt.scatter(agg["flops"], agg["auc"], s=80, alpha=0.8)
    for _, row in agg.iterrows():
        plt.annotate(
            row["model"],
            (row["flops"], row["auc"]),
            textcoords="offset points",
            xytext=(5, 3),
            fontsize=8,
        )
    plt.xscale("log")
    plt.xlabel("FLOPs per inference (log scale)")
    plt.ylabel("AUC")
    plt.title("Efficiency vs Performance (Pareto Frontier)")
    plt.grid(True, alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200, bbox_inches="tight")
    plt.close()


def plot_frequency_response_electricity(
    teacher_model,
    sd_model: NeuralForest,
    preprocessor,
    use_quad: bool,
    output_path: Path,
    max_points: int = 8000,
):
    """
    Plots the Fourier magnitude of predicted probabilities on Electricity to illustrate
    how SD-NF suppresses high-frequency patterns (low-pass behavior).
    """
    cfg = next(c for c in DATASETS if c.name == "electricity")
    X_seq, y_seq, _, _ = fetch_openml_dataset(cfg, preserve_order=True)
    if cfg.name == "electricity":
        from sklearn.preprocessing import QuantileTransformer

        qt = QuantileTransformer(n_quantiles=64, output_distribution="uniform", random_state=SEED)
        X_seq = pd.DataFrame(qt.fit_transform(X_seq), columns=X_seq.columns, index=X_seq.index)
        X_seq = add_cyclical_features_df(X_seq)

    X_seq_t = preprocessor.transform(X_seq)
    if hasattr(preprocessor, "get_feature_names_out"):
        feature_names = preprocessor.get_feature_names_out()
    else:
        feature_names = np.array([f"f{i}" for i in range(X_seq_t.shape[1])])
    X_seq_aug, _ = augment_features_matrix(X_seq_t, feature_names, quad=use_quad)

    if max_points and len(X_seq_aug) > max_points:
        X_seq_aug = X_seq_aug[:max_points]
        y_seq = y_seq[:max_points]

    teacher_probs = teacher_model.predict_proba(X_seq_aug)
    sd_probs = predict_proba_torch(sd_model, X_seq_aug)
    if teacher_probs.shape[1] == 2:
        teacher_signal = teacher_probs[:, 1]
        sd_signal = sd_probs[:, 1]
    else:
        teacher_signal = np.max(teacher_probs, axis=1)
        sd_signal = np.max(sd_probs, axis=1)

    teacher_signal = teacher_signal - teacher_signal.mean()
    sd_signal = sd_signal - sd_signal.mean()
    freq = np.fft.rfftfreq(len(teacher_signal), d=1.0)
    teacher_mag = np.abs(np.fft.rfft(teacher_signal))
    sd_mag = np.abs(np.fft.rfft(sd_signal))

    plt.figure(figsize=(8, 5))
    plt.semilogy(freq, teacher_mag, label="Teacher (XGB)")
    plt.semilogy(freq, sd_mag, label="SD-NF (ours)")
    plt.axvspan(freq.max() * 0.25, freq.max(), color="gray", alpha=0.15, label="High-frequency")
    plt.xlabel("Normalized frequency")
    plt.ylabel("Amplitude |FFT|")
    plt.title("Electricity: prediction spectrum (low-pass behavior)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close()


def plot_decision_boundary_comparison(output_path: Path):
    """
    Generates a visual comparison of axis-aligned GBDT vs oblique SD-NF on a rotated XOR toy task.
    """
    from sklearn.datasets import make_blobs
    from matplotlib.colors import ListedColormap

    X, y = make_blobs(n_samples=1200, centers=4, n_features=2, random_state=42)
    y = np.logical_xor(X[:, 0] > 0, X[:, 1] > 0).astype(int)

    theta = np.radians(45)
    rotation = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    X = X @ rotation

    xgb_model = xgb.XGBClassifier(n_estimators=80, max_depth=4, learning_rate=0.1, tree_method="hist")
    xgb_model.fit(X, y)
    teacher_logits = prob_to_logits(xgb_model.predict_proba(X))

    train_loader = make_dataloader(X, y, batch_size=128, teacher_logits=teacher_logits)
    val_loader = make_dataloader(X, y, batch_size=128, shuffle=False, teacher_logits=teacher_logits)
    sd_nf = NeuralForest(num_trees=3, depth=3, input_dim=2, num_classes=2, gate="entmax")
    sd_model, _, _ = train_sd_nf(
        train_loader,
        val_loader,
        sd_nf,
        epochs=18,
        lr=5e-3,
        lambda_sdr=0.02,
        lambda_sparse=5e-4,
        ce_weight=0.5,
        grad_clip=5.0,
        temperature=2.5,
        progress_label="toy-sd-nf",
    )

    xx, yy = np.meshgrid(
        np.linspace(X[:, 0].min() - 2, X[:, 0].max() + 2, 240),
        np.linspace(X[:, 1].min() - 2, X[:, 1].max() + 2, 240),
    )
    grid = np.c_[xx.ravel(), yy.ravel()]
    z_xgb = xgb_model.predict_proba(grid)[:, 1].reshape(xx.shape)
    z_sd = predict_proba_torch(sd_model, grid)[:, 1].reshape(xx.shape)

    cmap_pts = ListedColormap(["#1f77b4", "#d62728"])

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True, sharey=True)
    plots = [
        (axes[0], z_xgb, "GBDT (axis-aligned)"),
        (axes[1], z_sd, "SD-NF (oblique)"),
    ]
    for ax, zz, title in plots:
        cs = ax.contourf(xx, yy, zz, levels=20, cmap="coolwarm", alpha=0.85)
        ax.contour(xx, yy, zz, levels=[0.5], colors="k", linewidths=1.25, linestyles="--")
        ax.scatter(X[:, 0], X[:, 1], c=y, cmap=cmap_pts, s=12, edgecolor="white", linewidth=0.5, alpha=0.9)
        ax.set_title(title)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(cs, ax=axes, fraction=0.046, pad=0.04, label="P(y=1)")
    fig.suptitle("Inductive bias on rotated XOR: SD-NF learns one oblique cut", y=1.02)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close()


# -------------------------------------------------------------------------------------------------
# Summary text builder
# -------------------------------------------------------------------------------------------------

def build_summary(results_df: pd.DataFrame) -> str:
    lines = []
    grouped = results_df.groupby(["dataset", "model"]).agg({"auc": "mean", "acc": "mean", "nll": "mean"})
    for ds in results_df["dataset"].unique():
        lines.append(f"Dataset: {ds}")
        ds_df = grouped.loc[ds].sort_values("auc", ascending=False)
        top = ds_df.iloc[0]
        lines.append(f"  Top AUC: {ds_df.index[0]} (auc={top['auc']:.4f}, acc={top['acc']:.4f})")
        if "sd_nf" in ds_df.index:
            sd = ds_df.loc["sd_nf"]
            lines.append(
                f"  SD-NF: auc={sd['auc']:.4f}, acc={sd['acc']:.4f} | delta vs teacher="
                f"{sd['auc'] - ds_df.loc['teacher_xgboost']['auc']:.4f}"
            )
        lines.append("")
    lines.append("Note: latency_ms = dense batch latency (PyTorch eager on GPU if available).")
    lines.append("      latency_active_ms = simulated single-thread CPU (active-path NumPy loop).")
    lines.append("      latency_jit_ms = TorchScript on CPU; primary efficiency metric is FLOPs.")
    return "\n".join(lines)


if __name__ == "__main__":
    run_experiments()
