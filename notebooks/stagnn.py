"""STAGNN rebuild for NASA C-MAPSS.

Specification: Huang, He, and Sick, "Spatio-Temporal Attention Graph Neural
Network for Remaining Useful Life Prediction", arXiv:2401.15964.

The task attached 2405.04336v3.pdf. That file is Wen et al., Temporal and
Heterogeneous Graph Neural Network (THGNN), a different model. This module
follows the named STAGNN paper: covariance graph, two GCN layers, spatial
attention, two causal TCN layers, temporal attention, unified min-max
(STAGNN) and KMeans cluster min-max (STAGNN*).

Plain PyTorch only. The adjacency is dense. PyTorch Geometric is not used.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.cluster import KMeans
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import cmapss_window_features as base

WINDOW = 50
CAP = 125.0
BATCH = 100
LR = 0.001
KERNEL = 2
DROPOUT = 0.5
GCN_HIDDEN = 64
TCN_HIDDEN = (64, 10)
LEAKY_SLOPE = 0.2
SELECT_EPOCHS = 20
FULL_EPOCHS = 100
SMOKE_EPOCHS = 5
LAMBDA_PERCENTILES = (50, 75, 90)
HEADS_GRID = (1, 4)
SMOKE_PERCENTILE = 75
SMOKE_HEADS = 1
PREPROCESS_SEED = 42
VARIANTS = ("GNN", "AGNN", "TCN", "ATCN", "STGNN", "STAGNN", "STAGNN*")
ABLATION_VARIANTS = ("GNN", "AGNN", "TCN", "ATCN", "STGNN", "STAGNN")

# Table II of Huang et al. STAGNN is unified min-max. STAGNN* is cluster min-max.
PAPER_II = {
    ("STAGNN", "FD001"): (11.50, 187.2),
    ("STAGNN", "FD002"): (16.92, 1132.2),
    ("STAGNN", "FD003"): (11.05, 196.0),
    ("STAGNN", "FD004"): (19.33, 1443.4),
    ("STAGNN*", "FD001"): (11.50, 187.2),
    ("STAGNN*", "FD002"): (13.81, 826.3),
    ("STAGNN*", "FD003"): (11.05, 196.0),
    ("STAGNN*", "FD004"): (14.30, 1038.5),
}
# Table III, unified normalization only.
PAPER_III = {
    ("GNN", "FD001"): (13.07, 276.6),
    ("GNN", "FD002"): (17.95, 1545.8),
    ("GNN", "FD003"): (11.55, 207.8),
    ("GNN", "FD004"): (20.66, 2265.4),
    ("AGNN", "FD001"): (12.61, 270.1),
    ("AGNN", "FD002"): (17.91, 1244.1),
    ("AGNN", "FD003"): (11.31, 204.2),
    ("AGNN", "FD004"): (20.08, 2069.1),
    ("TCN", "FD001"): (11.63, 199.8),
    ("TCN", "FD002"): (22.09, 2968.8),
    ("TCN", "FD003"): (11.18, 208.7),
    ("TCN", "FD004"): (23.42, 3020.4),
    ("ATCN", "FD001"): (11.75, 218.4),
    ("ATCN", "FD002"): (21.88, 2193.9),
    ("ATCN", "FD003"): (13.34, 249.7),
    ("ATCN", "FD004"): (22.18, 2436.4),
    ("STGNN", "FD001"): (11.55, 192.6),
    ("STGNN", "FD002"): (17.63, 1314.3),
    ("STGNN", "FD003"): (11.18, 207.1),
    ("STGNN", "FD004"): (20.05, 1771.1),
    ("STAGNN", "FD001"): (11.50, 187.2),
    ("STAGNN", "FD002"): (16.92, 1132.2),
    ("STAGNN", "FD003"): (11.05, 196.0),
    ("STAGNN", "FD004"): (19.33, 1443.4),
}

ASSUMPTIONS = [
    "The attached PDF 2405.04336v3 is THGNN (Wen et al.), not STAGNN. The code follows Huang, He, and Sick, arXiv:2401.15964.",
    "Self-loops are added after the covariance threshold so every sensor has a neighbor and attention is defined.",
    "Lambda is a percentile of the off-diagonal absolute covariance on the fitting engines. The paper does not give a number.",
    "Attention head count M is chosen from {1, 4} on the validation engines. The FD001/FD002 fix check fixes M at 1 and the 75th percentile, with no search.",
    "A hyperparameter search, when it runs, trains for 20 epochs and also picks the layout. The paper's 100-epoch budget is used only for the final seeds.",
    "Two layouts exist. per_step builds a sensor graph at each cycle, maps the scalar to 64 features, and averages the sensors. node_series gives each sensor its 50-cycle window as the node feature, applies the same two GCN layers (50 to 64, then 64 to 64), and does not average sensors. The layout is chosen by STAGNN validation RMSE.",
    "node_series cannot view 64 features as 50 time steps. A shared Linear(64, 50) restores a window per sensor, then time and sensors are transposed. That linear is not in the paper. The TCN then reads channels (sensors + 3 settings) instead of 64.",
    "Temporal attention is a deviation from equations 8-9. Beta still sums to 1 over the 50 steps, but the weighted sequence is multiplied by 50 so uniform attention is the identity. Equation 9 alone would shrink features by about 1/50. Returned beta is still the probability vector.",
    "Each TCN stage is one causal convolution, kernel 2, dropout 0.5. Dilations are 1 and 2. There is no residual block. The receptive field is 4 cycles, so the default readout does not use only the last step.",
    "The three operating settings are min-max scaled on the fitting engines and concatenated before the temporal stack.",
    "The training loss is mean squared error on RUL/125. Predictions are multiplied by 125 before RMSE and NASA. The paper does not name the loss or this scaling.",
    "The default readout flattens every time step and channel into one linear layer. readout='last' keeps the old last-step head. The paper says fully connected layers and does not give their widths.",
    "LeakyReLU in the spatial attention uses slope 0.2, the default in the GAT paper that equation 6 cites.",
    "Validation RMSE is computed on every window of the held-out engines, with labels capped at 125, after rescaling predictions to cycles. Those engines run to failure, so the last cycle has RUL 0 and is not used as the selection target.",
    "Preprocessing (sensors, KMeans, min-max, covariance) is fit once with seed 42. The ten trials reseed only the network and the batch order.",
    "KMeans uses 1 cluster on FD001 and FD003 and 6 clusters on FD002 and FD004.",
    "Test engines shorter than 50 cycles are zero-padded at the front in normalized units.",
    "Sensors with training standard deviation below 0.01 are dropped by select_sensors. The paper lists 21 sensors.",
    "Ablations reuse the lambda percentile, head count, and layout selected for STAGNN on that subset. TCN and ATCN do not use the graph layout.",
    "Reported test metrics use the raw official RUL and, separately, that RUL clipped at 125. The paper does not say which of the two it prints.",
]


def project_root() -> Path:
    cwd = Path.cwd()
    for candidate in (cwd, cwd.parent):
        if (candidate / "processed_data" / "retained_features.json").exists():
            return candidate
    raise FileNotFoundError("Could not find processed_data/retained_features.json")


def result_paths(root: Path) -> tuple[Path, Path]:
    results = root / "results"
    figures = results / "stagnn_figures"
    figures.mkdir(parents=True, exist_ok=True)
    return results, figures


def _variant_flags(name: str) -> dict:
    if name not in VARIANTS:
        raise KeyError(name)
    return {
        "use_gnn": name not in {"TCN", "ATCN"},
        "spatial_attn": name in {"AGNN", "STAGNN", "STAGNN*"},
        "use_tcn": name not in {"GNN", "AGNN"},
        "temporal_attn": name in {"ATCN", "STAGNN", "STAGNN*"},
    }


class SpatialAttention(nn.Module):
    """Equation 6-7. One weight vector per head on the concatenated pair."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.weight = nn.Parameter(torch.empty(heads, 2 * dim))
        nn.init.xavier_uniform_(self.weight)
        self.leaky = nn.LeakyReLU(LEAKY_SLOPE)

    def forward(self, h: torch.Tensor, neighbor: torch.Tensor, return_alpha: bool = False):
        # h is (batch, time, sensors, features). neighbor is (sensors, sensors).
        left_w = self.weight[:, : h.shape[-1]]
        right_w = self.weight[:, h.shape[-1] :]
        left = torch.einsum("btsf,hf->bhts", h, left_w)
        right = torch.einsum("btsf,hf->bhts", h, right_w)
        scores = self.leaky(left.unsqueeze(-1) + right.unsqueeze(-2))
        mask = neighbor.view(1, 1, 1, neighbor.shape[0], neighbor.shape[1])
        scores = scores.masked_fill(~mask, -1.0e9)
        alpha = torch.softmax(scores, dim=-1)
        mixed = torch.einsum("bhtij,btjf->bhtif", alpha, h).mean(dim=1)
        if return_alpha:
            return mixed, alpha.mean(dim=(0, 1, 2))
        return mixed, None


class TemporalAttention(nn.Module):
    """Equation 8-9, with one scale change.

    Beta is a softmax over time, so it sums to 1. Equation 9 multiplies the
    sequence by beta and would shrink features by about 1/T when attention is
    flat. Multiplying the weighted sequence by T makes uniform attention the
    identity. This is a deviation from equation 9. The beta returned for plots
    still sums to 1.
    """

    def __init__(self, channels: int, heads: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(heads, channels))
        self.bias = nn.Parameter(torch.zeros(heads))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, h: torch.Tensor, return_beta: bool = False):
        # h is (batch, time, channels).
        steps = h.shape[1]
        raw = torch.einsum("btc,hc->bht", h, self.weight) + self.bias.view(1, -1, 1)
        beta = torch.softmax(torch.sigmoid(raw), dim=-1)
        mixed = (h.unsqueeze(1) * beta.unsqueeze(-1)).mean(dim=1) * steps
        if return_beta:
            return mixed, beta.mean(dim=(0, 1))
        return mixed, None


class CausalConv1d(nn.Module):
    def __init__(self, channels_in: int, channels_out: int, dilation: int):
        super().__init__()
        self.pad = (KERNEL - 1) * dilation
        self.conv = nn.Conv1d(channels_in, channels_out, KERNEL, dilation=dilation)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(F.pad(x, (self.pad, 0)))


class STAGNN(nn.Module):
    """Cascade in Figure 1.

    x is (batch, 50, sensors) and ops is (batch, 50, 3). layout='per_step'
    runs the GCN on each cycle and averages sensors. layout='node_series'
    uses the 50-cycle window as each sensor's feature vector, keeps every
    sensor, and rebuilds a length-50 sequence for the TCN. readout='flatten'
    feeds all time steps to the linear head. readout='last' keeps one step.
    The head output is RUL/125. predict() multiplies by 125.
    """

    def __init__(
        self,
        n_sensors: int,
        heads: int,
        a_hat: np.ndarray,
        neighbor: np.ndarray,
        name: str,
        readout: str = "flatten",
        layout: str = "node_series",
    ):
        super().__init__()
        if readout not in {"flatten", "last"}:
            raise ValueError(readout)
        if layout not in {"node_series", "per_step"}:
            raise ValueError(layout)
        flags = _variant_flags(name)
        self.name = name
        self.readout = readout
        self.layout = layout
        self.use_gnn = flags["use_gnn"]
        self.use_tcn = flags["use_tcn"]
        self.want_spatial = flags["spatial_attn"]
        self.want_temporal = flags["temporal_attn"]
        self.n_sensors = n_sensors
        self.register_buffer("a_hat", torch.as_tensor(a_hat, dtype=torch.float32))
        self.register_buffer("neighbor", torch.as_tensor(neighbor, dtype=torch.bool))

        if self.use_gnn:
            gcn_in = WINDOW if layout == "node_series" else 1
            self.gcn1 = nn.Linear(gcn_in, GCN_HIDDEN)
            self.gcn2 = nn.Linear(GCN_HIDDEN, GCN_HIDDEN)
            self.spatial1 = SpatialAttention(GCN_HIDDEN, heads) if self.want_spatial else None
            self.spatial2 = SpatialAttention(GCN_HIDDEN, heads) if self.want_spatial else None
            if layout == "node_series":
                self.series_restore = nn.Linear(GCN_HIDDEN, WINDOW)
                self.to_sequence = None
            else:
                self.series_restore = None
                self.to_sequence = nn.Linear(GCN_HIDDEN + 3, GCN_HIDDEN)
        else:
            self.series_restore = None
            self.to_sequence = nn.Linear(n_sensors + 3, TCN_HIDDEN[0])

        if self.use_tcn:
            if self.use_gnn and layout == "node_series":
                tcn_in = n_sensors + 3
            else:
                tcn_in = TCN_HIDDEN[0]
            self.tcn1 = CausalConv1d(tcn_in, TCN_HIDDEN[0], dilation=1)
            self.tcn2 = CausalConv1d(TCN_HIDDEN[0], TCN_HIDDEN[1], dilation=2)
            self.drop = nn.Dropout(DROPOUT)
            self.temporal1 = TemporalAttention(TCN_HIDDEN[0], heads) if self.want_temporal else None
            self.temporal2 = TemporalAttention(TCN_HIDDEN[1], heads) if self.want_temporal else None
            head_channels = TCN_HIDDEN[1]
        elif layout == "node_series":
            head_channels = n_sensors + 3
        else:
            head_channels = GCN_HIDDEN
        head_in = WINDOW * head_channels if readout == "flatten" else head_channels
        self.head = nn.Linear(head_in, 1)

    def _gcn(self, layer: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        # Kipf form: ReLU(A_hat X W + b). The sensor axis is the second-to-last.
        support = F.linear(x, layer.weight)
        mixed = torch.matmul(self.a_hat, support)
        return torch.relu(mixed + layer.bias)

    def _spatial_over_nodes(self, layer: SpatialAttention, h: torch.Tensor, return_attn: bool):
        # h is (batch, sensors, features). SpatialAttention expects a time axis.
        mixed, alpha = layer(h.unsqueeze(1), self.neighbor, return_alpha=return_attn)
        return mixed.squeeze(1), alpha

    def _readout(self, sequence: torch.Tensor) -> torch.Tensor:
        if self.readout == "last":
            features = sequence[:, -1, :]
        else:
            features = sequence.reshape(sequence.shape[0], -1)
        return self.head(features).squeeze(-1)

    def _temporal_stack(self, sequence: torch.Tensor, return_attn: bool):
        temporal_vector = None
        hidden = sequence.transpose(1, 2)
        hidden = self.drop(torch.relu(self.tcn1(hidden))).transpose(1, 2)
        if self.temporal1 is not None:
            hidden, _beta = self.temporal1(hidden, return_beta=False)
        hidden = hidden.transpose(1, 2)
        hidden = self.drop(torch.relu(self.tcn2(hidden))).transpose(1, 2)
        if self.temporal2 is not None:
            hidden, beta = self.temporal2(hidden, return_beta=return_attn)
            temporal_vector = beta
        return hidden, temporal_vector

    def forward(self, x: torch.Tensor, ops: torch.Tensor, return_attn: bool = False):
        spatial_matrix = None
        temporal_vector = None
        if self.use_gnn and self.layout == "node_series":
            h = x.transpose(1, 2)
            h = self._gcn(self.gcn1, h)
            if self.spatial1 is not None:
                h, alpha = self._spatial_over_nodes(self.spatial1, h, return_attn)
                spatial_matrix = alpha
            h = self._gcn(self.gcn2, h)
            if self.spatial2 is not None:
                h, alpha = self._spatial_over_nodes(self.spatial2, h, return_attn)
                spatial_matrix = alpha
            series = self.series_restore(h).transpose(1, 2)
            sequence = torch.cat([series, ops], dim=-1)
        elif self.use_gnn:
            h = x.unsqueeze(-1)
            h = self._gcn(self.gcn1, h)
            if self.spatial1 is not None:
                h, alpha = self.spatial1(h, self.neighbor, return_alpha=return_attn)
                spatial_matrix = alpha
            h = self._gcn(self.gcn2, h)
            if self.spatial2 is not None:
                h, alpha = self.spatial2(h, self.neighbor, return_alpha=return_attn)
                spatial_matrix = alpha
            pooled = h.mean(dim=2)
            sequence = self.to_sequence(torch.cat([pooled, ops], dim=-1))
        else:
            sequence = torch.relu(self.to_sequence(torch.cat([x, ops], dim=-1)))

        if self.use_tcn:
            sequence, temporal_vector = self._temporal_stack(sequence, return_attn)
        pred = self._readout(sequence)
        if return_attn:
            return pred, spatial_matrix, temporal_vector
        return pred


class RegimeScaler:
    """Unified min-max, or KMeans on the three settings then per-cluster min-max.

    Fit on the engine frame passed in. Test rows are assigned to the nearest
    training centroid. A constant sensor or an empty cluster scales to 0.
    """

    def __init__(self, mode: str, n_clusters: int):
        if mode not in {"unified", "cluster"}:
            raise ValueError(mode)
        self.mode = mode
        self.n_clusters = 1 if mode == "unified" else n_clusters
        self.kmeans: KMeans | None = None
        self.sensor_min: np.ndarray | None = None
        self.sensor_max: np.ndarray | None = None
        self.op_min: np.ndarray | None = None
        self.op_max: np.ndarray | None = None
        self.sensors: list[str] | None = None

    def fit(self, df: pd.DataFrame, sensors: list[str]) -> "RegimeScaler":
        self.sensors = list(sensors)
        ops = df[base.OP_COLS].to_numpy(dtype=float)
        values = df[sensors].to_numpy(dtype=float)
        self.op_min = ops.min(axis=0)
        self.op_max = ops.max(axis=0)
        if self.mode == "unified":
            labels = np.zeros(len(df), dtype=int)
        else:
            self.kmeans = KMeans(
                n_clusters=self.n_clusters,
                n_init=10,
                random_state=PREPROCESS_SEED,
            )
            labels = self.kmeans.fit_predict(ops)
        self.sensor_min = np.zeros((self.n_clusters, len(sensors)))
        self.sensor_max = np.ones((self.n_clusters, len(sensors)))
        for cluster in range(self.n_clusters):
            block = values[labels == cluster]
            if len(block) == 0:
                continue
            self.sensor_min[cluster] = block.min(axis=0)
            self.sensor_max[cluster] = block.max(axis=0)
        return self

    def _labels(self, df: pd.DataFrame) -> np.ndarray:
        if self.mode == "unified":
            return np.zeros(len(df), dtype=int)
        return self.kmeans.predict(df[base.OP_COLS].to_numpy(dtype=float))

    def transform(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        labels = self._labels(df)
        values = df[self.sensors].to_numpy(dtype=float)
        span = self.sensor_max - self.sensor_min
        span = np.where(span < 1e-8, 1.0, span)
        scaled = (values - self.sensor_min[labels]) / span[labels]
        ops = df[base.OP_COLS].to_numpy(dtype=float)
        op_span = np.where(self.op_max - self.op_min < 1e-8, 1.0, self.op_max - self.op_min)
        ops = (ops - self.op_min) / op_span
        return scaled.astype(np.float32), ops.astype(np.float32)


def covariance_graph(scaled: np.ndarray, percentile: float) -> tuple[np.ndarray, np.ndarray, float, int]:
    """Equation 5. Threshold is a percentile of |cov| because the paper's lambda is unnamed.

    Self-loops are added after the threshold. A_hat is the symmetric normalized
    adjacency used by the GCN. The boolean neighbor mask is used by attention.
    """
    if scaled.shape[0] < 2:
        raise ValueError("Covariance needs at least two cycles")
    cov = np.cov(scaled, rowvar=False)
    if cov.ndim == 0:
        cov = np.array([[float(cov)]])
    cov = np.atleast_2d(cov)
    off = np.abs(cov).copy()
    np.fill_diagonal(off, np.nan)
    finite = off[np.isfinite(off)]
    if finite.size == 0:
        lam = 0.0
    else:
        lam = float(np.nanpercentile(finite, percentile))
    neighbor = np.abs(cov) > lam
    np.fill_diagonal(neighbor, True)
    neighbor = np.logical_or(neighbor, neighbor.T)
    adjacency = neighbor.astype(np.float64)
    degree = adjacency.sum(axis=1)
    scale = 1.0 / np.sqrt(np.maximum(degree, 1e-8))
    a_hat = (scale[:, None] * adjacency) * scale[None, :]
    n_edges = int(neighbor.sum() - neighbor.shape[0]) // 2
    return a_hat.astype(np.float32), neighbor, lam, n_edges


def _window_view(values: np.ndarray) -> np.ndarray:
    view = np.lib.stride_tricks.sliding_window_view(values, WINDOW, axis=0)
    # view is (count, sensors or 3, window). Return (count, window, channels).
    return np.moveaxis(view, -1, 1).astype(np.float32, copy=False)


def make_windows(df: pd.DataFrame, scaled: np.ndarray, ops: np.ndarray, mode: str) -> dict:
    """mode 'all' keeps every stride-1 window. mode 'last' keeps one window per engine."""
    if mode not in {"all", "last"}:
        raise ValueError(mode)
    xs, os_, ys, units, cycles, official, padded = [], [], [], [], [], [], []
    has_rul = "RUL" in df.columns
    has_official = "official_rul" in df.columns
    offset = 0
    for unit, group in df.groupby("unit", sort=True):
        length = len(group)
        block_x = scaled[offset : offset + length]
        block_o = ops[offset : offset + length]
        offset += length
        if mode == "last":
            if length >= WINDOW:
                segment_x = block_x[-WINDOW:]
                segment_o = block_o[-WINDOW:]
                was_padded = 0
            else:
                pad_x = np.zeros((WINDOW - length, block_x.shape[1]), dtype=np.float32)
                pad_o = np.zeros((WINDOW - length, block_o.shape[1]), dtype=np.float32)
                segment_x = np.vstack([pad_x, block_x])
                segment_o = np.vstack([pad_o, block_o])
                was_padded = 1
            xs.append(segment_x)
            os_.append(segment_o)
            units.append(int(unit))
            cycles.append(int(group["cycle"].iloc[-1]))
            padded.append(was_padded)
            if has_official:
                official.append(float(group["official_rul"].dropna().iloc[0]))
            if has_rul:
                ys.append(float(min(group["RUL"].iloc[-1], CAP)))
            continue
        if length < WINDOW or not has_rul:
            continue
        count = length - WINDOW + 1
        xs.append(np.ascontiguousarray(_window_view(block_x)))
        os_.append(np.ascontiguousarray(_window_view(block_o)))
        rul = group["RUL"].to_numpy(dtype=float)[WINDOW - 1 :]
        ys.append(np.minimum(rul, CAP).astype(np.float32))
        units.append(np.full(count, int(unit), dtype=np.int32))
        cycles.append(group["cycle"].to_numpy()[WINDOW - 1 :])
    if offset != len(df):
        raise RuntimeError("Window rows and the frame drifted apart")
    if mode == "last":
        out = {
            "X": np.stack(xs).astype(np.float32),
            "ops": np.stack(os_).astype(np.float32),
            "unit": np.asarray(units, dtype=np.int32),
            "end_cycle": np.asarray(cycles, dtype=np.int32),
            "padded": np.asarray(padded, dtype=np.int32),
        }
        if official:
            out["official"] = np.asarray(official, dtype=np.float32)
        if ys:
            out["y"] = np.asarray(ys, dtype=np.float32)
        return out
    if not xs:
        raise ValueError("No full windows were created")
    return {
        "X": np.concatenate(xs),
        "ops": np.concatenate(os_),
        "y": np.concatenate(ys),
        "unit": np.concatenate(units),
        "end_cycle": np.concatenate(cycles),
    }


def prepare(df: pd.DataFrame, scaler: RegimeScaler, mode: str) -> dict:
    """Sort by engine and cycle, scale with an already fitted scaler, then window."""
    ordered = df.sort_values(["unit", "cycle"]).reset_index(drop=True)
    scaled, ops = scaler.transform(ordered)
    return make_windows(ordered, scaled, ops, mode)


def iter_batches(sensors: torch.Tensor, settings: torch.Tensor, target: torch.Tensor, seed: int, shuffle: bool):
    count = sensors.shape[0]
    generator = torch.Generator()
    generator.manual_seed(seed)
    order = torch.randperm(count, generator=generator) if shuffle else torch.arange(count)
    for start in range(0, count, BATCH):
        index = order[start : start + BATCH]
        yield sensors[index], settings[index], target[index]


def train_network(model: STAGNN, windows: dict, epochs: int, seed: int, log_every: int = 10) -> list[float]:
    """Minimize MSE on RUL/125. Returns that scaled loss for each epoch.

    The network is updated in place. predict() multiplies outputs by 125.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    sensors = torch.from_numpy(np.ascontiguousarray(windows["X"]))
    settings = torch.from_numpy(np.ascontiguousarray(windows["ops"]))
    target = torch.from_numpy(np.ascontiguousarray(windows["y"])) / CAP
    history = []
    for epoch in range(1, epochs + 1):
        total = 0.0
        seen = 0
        epoch_started = time.perf_counter()
        for batch_x, batch_o, batch_y in iter_batches(sensors, settings, target, seed + epoch, shuffle=True):
            optimizer.zero_grad()
            pred = model(batch_x, batch_o)
            loss = F.mse_loss(pred, batch_y)
            if not torch.isfinite(loss):
                raise RuntimeError(f"Non-finite loss at epoch {epoch}")
            loss.backward()
            optimizer.step()
            total += float(loss.detach()) * len(batch_y)
            seen += len(batch_y)
        scaled_mse = total / max(seen, 1)
        history.append(scaled_mse)
        elapsed = time.perf_counter() - epoch_started
        progress = project_root() / "results" / "stagnn_train_progress.log"
        progress.parent.mkdir(parents=True, exist_ok=True)
        with progress.open("a", encoding="utf-8") as handle:
            handle.write(
                f"{time.strftime('%H:%M:%S')} {model.name} {model.layout} "
                f"epoch {epoch}/{epochs} mse {scaled_mse:.6f} {elapsed:.1f}s\n"
            )
        if epoch == 1 or epoch == epochs or epoch % log_every == 0:
            print(
                f"    epoch {epoch}/{epochs} train MSE (y/125) {scaled_mse:.6f} ({elapsed:.1f}s)",
                flush=True,
            )
    return history


@torch.no_grad()
def predict(model: STAGNN, windows: dict, with_attn: bool = False):
    model.eval()
    preds = []
    spatial = None
    temporal = None
    x = torch.from_numpy(np.ascontiguousarray(windows["X"]))
    ops = torch.from_numpy(np.ascontiguousarray(windows["ops"]))
    for start in range(0, len(x), BATCH):
        stop = start + BATCH
        if with_attn and start == 0:
            pred, spatial, temporal = model(x[start:stop], ops[start:stop], return_attn=True)
            if spatial is not None:
                spatial = spatial.detach().cpu().numpy()
            if temporal is not None:
                temporal = temporal.detach().cpu().numpy()
        else:
            pred = model(x[start:stop], ops[start:stop])
        preds.append(pred.detach().cpu().numpy())
    # The network is trained on RUL/125. Scoring uses cycles.
    return np.concatenate(preds) * CAP, spatial, temporal


def score_targets(y_raw: np.ndarray, y_pred: np.ndarray) -> dict:
    raw = base.evaluate(y_raw, y_pred)
    clipped = np.minimum(y_raw, CAP)
    capped = base.evaluate(clipped, y_pred)
    return {
        "rmse_raw": raw["RMSE"],
        "mae_raw": raw["MAE"],
        "nasa_raw": raw["NASA"],
        "rmse_capped": capped["RMSE"],
        "mae_capped": capped["MAE"],
        "nasa_capped": capped["NASA"],
    }


def _fit_bundle(df: pd.DataFrame, mode: str, subset: str, percentile: float):
    sensors, audit = base.select_sensors(df)
    scaler = RegimeScaler(mode, base.REGIME_COUNTS[subset]).fit(df, sensors)
    scaled, _ops = scaler.transform(df)
    a_hat, neighbor, lam, n_edges = covariance_graph(scaled, percentile)
    print(
        f"  fit {mode} on {df['unit'].nunique()} engines, {len(df)} cycles, "
        f"{len(sensors)} sensors, lambda {lam:.6f} ({percentile:g}th |cov|), "
        f"undirected edges {n_edges}",
        flush=True,
    )
    return {
        "sensors": sensors,
        "audit": audit,
        "scaler": scaler,
        "a_hat": a_hat,
        "neighbor": neighbor,
        "lambda": lam,
        "edges": n_edges,
        "percentile": percentile,
    }


def _new_model(
    name: str,
    bundle: dict,
    heads: int,
    seed: int,
    readout: str = "flatten",
    layout: str = "node_series",
) -> STAGNN:
    torch.manual_seed(seed)
    return STAGNN(
        len(bundle["sensors"]),
        heads,
        bundle["a_hat"],
        bundle["neighbor"],
        name,
        readout=readout,
        layout=layout,
    )


def _window_rmse(model: STAGNN, windows: dict) -> float:
    pred, _, _ = predict(model, windows)
    return float(np.sqrt(np.mean((pred - windows["y"]) ** 2)))


def select_hyperparams(train_df, val_df, subset: str, epochs: int) -> dict:
    """Pick percentile, head count, and layout on validation windows only."""
    rows = []
    best = None
    best_rank = None
    for percentile in LAMBDA_PERCENTILES:
        bundle = _fit_bundle(train_df, "unified", subset, percentile)
        train_w = prepare(train_df, bundle["scaler"], "all")
        val_w = prepare(val_df, bundle["scaler"], "all")
        for heads in HEADS_GRID:
            for layout in ("node_series", "per_step"):
                print(
                    f"  search {subset} percentile {percentile} heads {heads} layout {layout}",
                    flush=True,
                )
                model = _new_model("STAGNN", bundle, heads, PREPROCESS_SEED, layout=layout)
                train_network(model, train_w, epochs, PREPROCESS_SEED)
                rmse = _window_rmse(model, val_w)
                row = {
                    "subset": subset,
                    "percentile": percentile,
                    "heads": heads,
                    "layout": layout,
                    "readout": "flatten",
                    "lambda": bundle["lambda"],
                    "edges": bundle["edges"],
                    "val_window_rmse": rmse,
                    "epochs": epochs,
                }
                rows.append(row)
                print(f"    val window RMSE {rmse:.4f}", flush=True)
                # Tie: fewer heads, then the sparser graph, then node_series.
                rank = (rmse, heads, -percentile, 0 if layout == "node_series" else 1)
                if best_rank is None or rank < best_rank:
                    best = row
                    best_rank = rank
                del model
    print(
        f"  selected {subset}: percentile {best['percentile']}, heads {best['heads']}, "
        f"layout {best['layout']}, val window RMSE {best['val_window_rmse']:.4f}",
        flush=True,
    )
    return {"best": best, "rows": rows}


def _prediction_frame(subset, name, seed, windows, pred) -> pd.DataFrame:
    frame = pd.DataFrame({
        "subset": subset,
        "model": name,
        "seed": seed,
        "unit": windows["unit"],
        "y_pred": pred,
        "padded": windows["padded"],
    })
    if "official" in windows:
        frame["y_raw"] = windows["official"]
        frame["y_capped"] = np.minimum(windows["official"], CAP)
    return frame


def run_subset(subset: str, train_df, val_df, test_df, config: dict) -> dict:
    full = pd.concat([train_df, val_df], ignore_index=True)
    overlap = set(train_df["unit"]).intersection(val_df["unit"])
    if overlap:
        raise ValueError(f"{subset} train and validation share engines")
    if config["search"]:
        print(f"{subset}: selecting lambda and heads on the 80/20 engine split", flush=True)
        search = select_hyperparams(train_df, val_df, subset, config["select_epochs"])
        chosen = search["best"]
    else:
        chosen = {
            "subset": subset,
            "percentile": SMOKE_PERCENTILE,
            "heads": SMOKE_HEADS,
            "layout": "node_series",
            "readout": "flatten",
            "lambda": np.nan,
            "edges": np.nan,
            "val_window_rmse": np.nan,
            "epochs": 0,
        }
        search = {"best": chosen, "rows": [chosen]}
        print(
            f"{subset}: search skipped, percentile {SMOKE_PERCENTILE}, heads {SMOKE_HEADS}, "
            f"layout {chosen['layout']}, readout flatten",
            flush=True,
        )

    print(f"{subset}: refit on all {full['unit'].nunique()} training engines for the test runs", flush=True)
    bundles = {
        "unified": _fit_bundle(full, "unified", subset, chosen["percentile"]),
        "cluster": _fit_bundle(full, "cluster", subset, chosen["percentile"]),
    }
    test_windows = {
        "unified": prepare(test_df, bundles["unified"]["scaler"], "last"),
        "cluster": prepare(test_df, bundles["cluster"]["scaler"], "last"),
    }
    train_windows = {
        "unified": prepare(full, bundles["unified"]["scaler"], "all"),
        "cluster": prepare(full, bundles["cluster"]["scaler"], "all"),
    }
    short = int(test_windows["unified"]["padded"].sum())
    print(f"  test engines {len(test_windows['unified']['unit'])}, padded because shorter than {WINDOW}: {short}", flush=True)

    metric_rows = []
    pred_frames = []
    attention = {}
    names = list(ABLATION_VARIANTS) + ["STAGNN*"]
    for name in names:
        mode = "cluster" if name == "STAGNN*" else "unified"
        bundle = bundles[mode]
        train_w = train_windows[mode]
        test_w = test_windows[mode]
        for seed in config["seeds"]:
            print(f"  {subset} {name} seed {seed}", flush=True)
            model = _new_model(
                name,
                bundle,
                int(chosen["heads"]),
                seed,
                readout=chosen.get("readout", "flatten"),
                layout=chosen["layout"],
            )
            if seed == config["seeds"][0] and name == "STAGNN":
                n_param = sum(p.numel() for p in model.parameters())
                print(f"    parameters {n_param} layout {chosen['layout']}", flush=True)
            train_network(model, train_w, config["epochs"], seed)
            want_attn = name == "STAGNN" and seed == config["seeds"][0]
            pred, spatial, temporal = predict(model, test_w, with_attn=want_attn)
            scores = score_targets(test_w["official"], pred)
            metric_rows.append({
                "subset": subset,
                "model": name,
                "seed": seed,
                "heads": int(chosen["heads"]),
                "layout": chosen["layout"] if _variant_flags(name)["use_gnn"] else "n/a",
                "readout": chosen.get("readout", "flatten"),
                "percentile": chosen["percentile"],
                "lambda": bundle["lambda"],
                "edges": bundle["edges"],
                "n_sensors": len(bundle["sensors"]),
                "sensors": ",".join(bundle["sensors"]),
                "normalization": mode,
                "epochs": config["epochs"],
                "run_mode": config["run_mode"],
                **scores,
            })
            pred_frames.append(_prediction_frame(subset, name, seed, test_w, pred))
            if want_attn:
                attention = {
                    "spatial": spatial,
                    "temporal": temporal,
                    "sensors": bundle["sensors"],
                }
            del model
    return {
        "metrics": pd.DataFrame(metric_rows),
        "predictions": pd.concat(pred_frames, ignore_index=True),
        "search": pd.DataFrame(search["rows"]),
        "attention": attention,
    }


def summarize(metrics: pd.DataFrame, baseline: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    group_cols = ["subset", "model", "run_mode", "epochs", "normalization"]
    agg = (
        metrics.groupby(group_cols, as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            rmse_raw_mean=("rmse_raw", "mean"),
            rmse_raw_std=("rmse_raw", "std"),
            nasa_raw_mean=("nasa_raw", "mean"),
            nasa_raw_std=("nasa_raw", "std"),
            rmse_capped_mean=("rmse_capped", "mean"),
            rmse_capped_std=("rmse_capped", "std"),
            nasa_capped_mean=("nasa_capped", "mean"),
            nasa_capped_std=("nasa_capped", "std"),
        )
    )
    comparison_rows = []
    for _, row in agg.iterrows():
        if row["model"] not in {"STAGNN", "STAGNN*"}:
            continue
        paper_rmse, paper_score = PAPER_II[(row["model"], row["subset"])]
        base_row = baseline.loc[baseline["subset"] == row["subset"]].iloc[0]
        comparison_rows.append({
            **row.to_dict(),
            "paper_rmse": paper_rmse,
            "paper_score": paper_score,
            "rmse_gap_vs_paper_raw": row["rmse_raw_mean"] - paper_rmse,
            "baseline_rmse": base_row["baseline_rmse"],
            "baseline_nasa": base_row["baseline_nasa"],
        })
    ablation_rows = []
    for _, row in agg.iterrows():
        if row["model"] not in ABLATION_VARIANTS:
            continue
        paper_rmse, paper_score = PAPER_III[(row["model"], row["subset"])]
        ablation_rows.append({
            **row.to_dict(),
            "paper_rmse": paper_rmse,
            "paper_score": paper_score,
            "rmse_gap_vs_paper_raw": row["rmse_raw_mean"] - paper_rmse,
        })
    return pd.DataFrame(comparison_rows), pd.DataFrame(ablation_rows)


def load_baseline(results: Path) -> pd.DataFrame:
    path = results / "window_comparison.csv"
    table = pd.read_csv(path)
    chosen = table[table["model"] == "XGBoost | regime_smooth"].copy()
    if chosen.empty:
        raise FileNotFoundError("window_comparison.csv has no XGBoost | regime_smooth rows")
    return pd.DataFrame({
        "subset": chosen["subset"].to_numpy(),
        "baseline_rmse": chosen["RMSE"].to_numpy(dtype=float),
        "baseline_nasa": chosen["NASA"].to_numpy(dtype=float),
    })


def save_attention(figures: Path, subset: str, attention: dict):
    if not attention or attention.get("spatial") is None:
        return
    spatial = attention["spatial"]
    labels = attention["sensors"]
    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(spatial, cmap="viridis")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_title(f"{subset} STAGNN spatial attention, first test batch, last spatial layer")
    fig.colorbar(image, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(figures / f"attention_spatial_{subset}.png", dpi=150)
    plt.close(fig)
    if attention.get("temporal") is not None:
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.plot(attention["temporal"])
        ax.set_xlabel("Time step in the 50-cycle window")
        ax.set_ylabel("Mean temporal weight")
        ax.set_title(f"{subset} STAGNN temporal attention, last TCN layer")
        fig.tight_layout()
        fig.savefig(figures / f"attention_temporal_{subset}.png", dpi=150)
        plt.close(fig)
    np.savez(
        figures / f"attention_{subset}_STAGNN.npz",
        spatial=spatial,
        temporal=attention["temporal"] if attention.get("temporal") is not None else np.array([]),
        sensors=np.array(labels),
    )


def save_prediction_plots(figures: Path, predictions: pd.DataFrame):
    main = predictions[predictions["model"].isin(["STAGNN", "STAGNN*"])]
    for (subset, model), group in main.groupby(["subset", "model"]):
        averaged = group.groupby("unit", as_index=False).agg(
            y_raw=("y_raw", "first"),
            y_pred=("y_pred", "mean"),
            y_std=("y_pred", "std"),
        )
        order = np.argsort(averaged["y_raw"].to_numpy())
        true = averaged["y_raw"].to_numpy()[order]
        pred = averaged["y_pred"].to_numpy()[order]
        fig, ax = plt.subplots(figsize=(8, 4))
        ax.plot(true, label="Official RUL", color="black", linewidth=1.5)
        ax.plot(pred, label=f"{model} mean", color="C0", linewidth=1.2)
        ax.set_xlabel("Test engines sorted by official RUL")
        ax.set_ylabel("RUL (cycles)")
        ax.set_title(f"{subset} {model}")
        ax.legend()
        fig.tight_layout()
        safe = model.replace("*", "star")
        fig.savefig(figures / f"pred_vs_true_{subset}_{safe}.png", dpi=150)
        plt.close(fig)


def load_results(root: Path | None = None) -> dict:
    root = project_root() if root is None else root
    results, _figures = result_paths(root)
    needed = [
        "stagnn_comparison.csv",
        "stagnn_ablation.csv",
        "stagnn_predictions.csv",
        "stagnn_search.csv",
        "stagnn_metrics.csv",
        "stagnn_run_meta.json",
    ]
    missing = [name for name in needed if not (results / name).exists()]
    if missing:
        raise FileNotFoundError(
            "Missing saved STAGNN results: " + ", ".join(missing) + ". Set RECOMPUTE = True."
        )
    meta = json.loads((results / "stagnn_run_meta.json").read_text(encoding="utf-8"))
    return {
        "comparison": pd.read_csv(results / "stagnn_comparison.csv"),
        "ablation": pd.read_csv(results / "stagnn_ablation.csv"),
        "predictions": pd.read_csv(results / "stagnn_predictions.csv"),
        "search": pd.read_csv(results / "stagnn_search.csv"),
        "metrics": pd.read_csv(results / "stagnn_metrics.csv"),
        "meta": meta,
    }


def run(smoke: bool = True) -> dict:
    """Train and score. smoke is one seed, five epochs, FD001, no validation search."""
    started = time.perf_counter()
    root = project_root()
    results, figures = result_paths(root)
    baseline = load_baseline(results)
    config = {
        "smoke": smoke,
        "run_mode": "smoke" if smoke else "full",
        "epochs": SMOKE_EPOCHS if smoke else FULL_EPOCHS,
        "select_epochs": 0 if smoke else SELECT_EPOCHS,
        "seeds": [PREPROCESS_SEED] if smoke else list(range(PREPROCESS_SEED, PREPROCESS_SEED + 10)),
        "search": not smoke,
        "subsets": ["FD001"] if smoke else list(base.SUBSETS),
    }
    print(
        f"STAGNN run_mode {config['run_mode']} device cpu "
        f"torch {torch.__version__} epochs {config['epochs']} seeds {config['seeds']}",
        flush=True,
    )
    metric_parts = []
    pred_parts = []
    search_parts = []
    for subset in config["subsets"]:
        print(f"\n{subset}", flush=True)
        train_df, val_df, test_df = base.load_split_frames(
            root / "processed_data", root / "data", subset
        )
        # load_split_frames already rejects a shared engine id.
        part = run_subset(subset, train_df, val_df, test_df, config)
        metric_parts.append(part["metrics"])
        pred_parts.append(part["predictions"])
        search_parts.append(part["search"])
        save_attention(figures, subset, part["attention"])
    metrics = pd.concat(metric_parts, ignore_index=True)
    predictions = pd.concat(pred_parts, ignore_index=True)
    search = pd.concat(search_parts, ignore_index=True)
    comparison, ablation = summarize(metrics, baseline)
    save_prediction_plots(figures, predictions)
    metrics.to_csv(results / "stagnn_metrics.csv", index=False)
    predictions.to_csv(results / "stagnn_predictions.csv", index=False)
    search.to_csv(results / "stagnn_search.csv", index=False)
    comparison.to_csv(results / "stagnn_comparison.csv", index=False)
    ablation.to_csv(results / "stagnn_ablation.csv", index=False)
    elapsed = time.perf_counter() - started
    meta = {
        "run_mode": config["run_mode"],
        "epochs": config["epochs"],
        "seeds": config["seeds"],
        "search": config["search"],
        "select_epochs": config["select_epochs"],
        "subsets": config["subsets"],
        "elapsed_seconds": elapsed,
        "torch": torch.__version__,
        "device": "cpu",
        "assumptions": ASSUMPTIONS,
    }
    (results / "stagnn_run_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nWrote results in {elapsed:.1f}s", flush=True)
    print(comparison.to_string(index=False), flush=True)
    return {
        "comparison": comparison,
        "ablation": ablation,
        "predictions": predictions,
        "search": search,
        "metrics": metrics,
        "meta": meta,
    }


def check_fixes() -> None:
    """Fail fast if uniform temporal attention is not the identity, or a layout cannot run."""
    layer = TemporalAttention(8, heads=2)
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
        sample = torch.randn(4, WINDOW, 8)
        out, beta = layer(sample, return_beta=True)
    gap = float((out - sample).abs().max())
    beta_sum = float(beta.sum())
    print(f"uniform attention max |output - input| {gap:.3e}", flush=True)
    print(f"beta sum over time {beta_sum:.6f}", flush=True)
    if gap > 1e-5 or abs(beta_sum - 1.0) > 1e-5:
        raise RuntimeError("Temporal attention scale check failed")

    n_sensors = 5
    eye = np.eye(n_sensors, dtype=np.float32)
    neighbor = np.ones((n_sensors, n_sensors), dtype=bool)
    sensors = torch.randn(3, WINDOW, n_sensors)
    settings = torch.randn(3, WINDOW, 3)
    for layout in ("node_series", "per_step"):
        for readout in ("flatten", "last"):
            for name in ABLATION_VARIANTS:
                model = STAGNN(n_sensors, 1, eye, neighbor, name, readout=readout, layout=layout)
                pred, spatial, temporal = model(sensors, settings, return_attn=True)
                if pred.shape != (3,):
                    raise RuntimeError(f"{name} {layout} {readout} pred {tuple(pred.shape)}")
                if name in {"AGNN", "STAGNN"} and (spatial is None or spatial.shape != (n_sensors, n_sensors)):
                    raise RuntimeError(f"{name} {layout} spatial {None if spatial is None else spatial.shape}")
                if name in {"ATCN", "STAGNN"} and (temporal is None or temporal.shape != (WINDOW,)):
                    raise RuntimeError(f"{name} {layout} temporal {None if temporal is None else temporal.shape}")
                if readout == "flatten" and model.head.in_features % WINDOW != 0:
                    raise RuntimeError(f"{name} {layout} head {model.head.in_features} is not a multiple of {WINDOW}")
    probe = STAGNN(n_sensors, 1, eye, neighbor, "STAGNN", readout="flatten", layout="node_series")
    probe(sensors, settings).sum().backward()
    print(
        f"node_series STAGNN flatten head in {probe.head.in_features}, backward ok",
        flush=True,
    )
    print("fix checks passed", flush=True)


def _append_rows(path: Path, rows: list[dict]) -> None:
    frame = pd.DataFrame(rows)
    frame.to_csv(path, mode="a", header=not path.exists(), index=False)


def _train_variant(name, bundle, train_w, val_w, seed, epochs, layout) -> tuple[dict, list[float]]:
    uses_graph = _variant_flags(name)["use_gnn"]
    applied = layout if uses_graph else "n/a"
    print(f"  {name} layout {applied} readout flatten", flush=True)
    model = _new_model(
        name,
        bundle,
        SMOKE_HEADS,
        seed,
        readout="flatten",
        layout=layout if uses_graph else "node_series",
    )
    n_param = sum(parameter.numel() for parameter in model.parameters())
    print(f"    parameters {n_param}", flush=True)
    history = train_network(model, train_w, epochs, seed, log_every=5)
    rmse = _window_rmse(model, val_w)
    print(f"    val window RMSE {rmse:.4f}", flush=True)
    row = {
        "subset": bundle["subset"],
        "model": name,
        "layout": applied,
        "readout": "flatten",
        "seed": seed,
        "epochs": epochs,
        "val_window_rmse": rmse,
        "parameters": n_param,
        "train_mse_first": history[0],
        "train_mse_last": history[-1],
        "percentile": bundle["percentile"],
        "heads": SMOKE_HEADS,
        "lambda": bundle["lambda"],
        "edges": bundle["edges"],
        "n_sensors": len(bundle["sensors"]),
        "normalization": "unified",
    }
    del model
    return row, history


def _plot_fix_subset(figures: Path, subset: str, ablation: pd.DataFrame, curves: pd.DataFrame, chosen_layout: str) -> None:
    order = list(ABLATION_VARIANTS)
    subset_scores = ablation[ablation["subset"] == subset].copy()
    subset_scores["model"] = pd.Categorical(subset_scores["model"], order, ordered=True)
    subset_scores = subset_scores.sort_values("model")
    fig, ax = plt.subplots(figsize=(8, 4))
    colors = ["C0" if model not in {"STAGNN", "STGNN", "TCN"} else "C3" if model == "STAGNN" else "C2" for model in subset_scores["model"]]
    ax.bar(subset_scores["model"].astype(str), subset_scores["val_window_rmse"], color=colors)
    ax.set_ylabel("Validation window RMSE (cycles)")
    epochs = int(subset_scores["epochs"].iloc[0])
    ax.set_title(f"{subset} validation RMSE, layout {chosen_layout}, {epochs} epochs, 1 seed")
    fig.tight_layout()
    fig.savefig(figures / f"fix_val_rmse_{subset}.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4.5))
    loss = curves[(curves["subset"] == subset) & (curves["stage"] == "ablation")]
    for model in order:
        group = loss[loss["model"] == model]
        if group.empty:
            continue
        ax.plot(group["epoch"], group["train_mse_scaled"], label=model)
    held_out = curves[
        (curves["subset"] == subset)
        & (curves["stage"] == "layout_search")
        & (curves["model"] == "STAGNN")
        & (curves["layout"] != chosen_layout)
    ]
    if not held_out.empty:
        other = str(held_out["layout"].iloc[0])
        ax.plot(
            held_out["epoch"],
            held_out["train_mse_scaled"],
            linestyle="--",
            color="gray",
            label=f"STAGNN {other} (not selected)",
        )
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Train MSE on RUL / 125")
    ax.set_title(f"{subset} train loss")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures / f"fix_loss_{subset}.png", dpi=150)
    plt.close(fig)


def _gate_line(ablation: pd.DataFrame, subset: str) -> str:
    group = ablation[ablation["subset"] == subset]
    scores = {row.model: float(row.val_window_rmse) for row in group.itertuples()}
    missing = [name for name in ("STAGNN", "STGNN", "TCN") if name not in scores]
    if missing:
        return f"{subset}: missing {missing}"
    beats = scores["STAGNN"] < scores["STGNN"] and scores["STAGNN"] < scores["TCN"]
    return (
        f"{subset}: STAGNN {scores['STAGNN']:.4f}, STGNN {scores['STGNN']:.4f}, "
        f"TCN {scores['TCN']:.4f}. STAGNN beats both on validation: {beats}. "
        "The 10-seed test protocol was not started."
    )


def run_validation_ablation(
    epochs: int = 40,
    subsets: tuple[str, ...] = ("FD001", "FD002"),
    seed: int = PREPROCESS_SEED,
    reset: bool = True,
) -> pd.DataFrame:
    """Train the six unified-normalization ablations and score validation windows.

    Layout is chosen from STAGNN validation RMSE. The test file is not scored.
    Lambda stays at the 75th percentile and the head count stays at 1.
    """
    started = time.perf_counter()
    root = project_root()
    results, figures = result_paths(root)
    paths = {
        "search": results / "stagnn_fix_layout_search.csv",
        "ablation": results / "stagnn_fix_ablation.csv",
        "curves": results / "stagnn_fix_loss_curves.csv",
    }
    if reset:
        for path in paths.values():
            if path.exists():
                path.unlink()
        for path in figures.glob("fix_*.png"):
            path.unlink()
        progress = results / "stagnn_train_progress.log"
        if progress.exists():
            progress.unlink()
    for subset in subsets:
        print(f"\n{subset}: fit on the training split only. Test labels are not used.", flush=True)
        train_df, val_df, _test_df = base.load_split_frames(
            root / "processed_data", root / "data", subset
        )
        bundle = _fit_bundle(train_df, "unified", subset, SMOKE_PERCENTILE)
        bundle["subset"] = subset
        train_w = prepare(train_df, bundle["scaler"], "all")
        val_w = prepare(val_df, bundle["scaler"], "all")
        print(
            f"  train windows {len(train_w['y'])}, val windows {len(val_w['y'])}, "
            f"sensors {len(bundle['sensors'])}",
            flush=True,
        )
        layout_rows = []
        histories = {}
        for layout in ("node_series", "per_step"):
            print(f"  layout search STAGNN {layout}", flush=True)
            row, history = _train_variant("STAGNN", bundle, train_w, val_w, seed, epochs, layout)
            layout_rows.append({
                "subset": subset,
                "layout": layout,
                "val_window_rmse": row["val_window_rmse"],
                "parameters": row["parameters"],
                "train_mse_first": row["train_mse_first"],
                "train_mse_last": row["train_mse_last"],
                "epochs": epochs,
                "seed": seed,
            })
            histories[layout] = history
            _append_rows(paths["curves"], [
                {
                    "subset": subset,
                    "model": "STAGNN",
                    "layout": layout,
                    "stage": "layout_search",
                    "epoch": epoch,
                    "train_mse_scaled": loss,
                }
                for epoch, loss in enumerate(history, start=1)
            ])
        search_frame = pd.DataFrame(layout_rows)
        _append_rows(paths["search"], layout_rows)
        winner = min(
            layout_rows,
            key=lambda item: (item["val_window_rmse"], 0 if item["layout"] == "node_series" else 1),
        )
        chosen = winner["layout"]
        print(
            f"  selected {subset} layout {chosen}, val window RMSE {winner['val_window_rmse']:.4f}",
            flush=True,
        )
        chosen_row = {
            "subset": subset,
            "model": "STAGNN",
            "layout": chosen,
            "readout": "flatten",
            "seed": seed,
            "epochs": epochs,
            "val_window_rmse": winner["val_window_rmse"],
            "parameters": winner["parameters"],
            "train_mse_first": winner["train_mse_first"],
            "train_mse_last": winner["train_mse_last"],
            "percentile": bundle["percentile"],
            "heads": SMOKE_HEADS,
            "lambda": bundle["lambda"],
            "edges": bundle["edges"],
            "n_sensors": len(bundle["sensors"]),
            "normalization": "unified",
        }
        ablation_rows = [chosen_row]
        _append_rows(paths["curves"], [
            {
                "subset": subset,
                "model": "STAGNN",
                "layout": chosen,
                "stage": "ablation",
                "epoch": epoch,
                "train_mse_scaled": loss,
            }
            for epoch, loss in enumerate(histories[chosen], start=1)
        ])
        for name in ABLATION_VARIANTS:
            if name == "STAGNN":
                continue
            row, history = _train_variant(name, bundle, train_w, val_w, seed, epochs, chosen)
            ablation_rows.append(row)
            _append_rows(paths["curves"], [
                {
                    "subset": subset,
                    "model": name,
                    "layout": row["layout"],
                    "stage": "ablation",
                    "epoch": epoch,
                    "train_mse_scaled": loss,
                }
                for epoch, loss in enumerate(history, start=1)
            ])
        _append_rows(paths["ablation"], ablation_rows)
        ablation = pd.read_csv(paths["ablation"])
        curves = pd.read_csv(paths["curves"])
        _plot_fix_subset(figures, subset, ablation, curves, chosen)
        print(_gate_line(ablation, subset), flush=True)
    ablation = pd.read_csv(paths["ablation"])
    elapsed = time.perf_counter() - started
    meta = {
        "epochs": epochs,
        "seed": seed,
        "subsets": list(subsets),
        "readout": "flatten",
        "percentile": SMOKE_PERCENTILE,
        "heads": SMOKE_HEADS,
        "target_scale": CAP,
        "elapsed_seconds": elapsed,
        "test_scored": False,
        "full_protocol_started": False,
        "gates": [_gate_line(ablation, subset) for subset in ablation["subset"].unique()],
        "assumptions": ASSUMPTIONS,
    }
    (results / "stagnn_fix_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nValidation ablation finished in {elapsed:.1f}s", flush=True)
    print(ablation.to_string(index=False), flush=True)
    return ablation


if __name__ == "__main__":
    run(smoke=True)
