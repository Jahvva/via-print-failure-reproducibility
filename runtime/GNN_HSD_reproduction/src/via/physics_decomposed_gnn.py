"""Physics-Decomposed Cumulative Hazard GNN (PD-GNN) for Tolerance-Agile Via Screening.

Key methodological innovations:
1. Optical-Ambit Relation Disentanglement: separates G3 inter-via edges into
   short-range optical proximity (d_ij <= 142 nm, relation 1) and long-range
   cardinal structural context (d_ij > 142 nm, relation 2), preventing distant
   layout neighbors from diluting local optical interference messages.
2. Physics-Decomposed Additive Hazard Head: decouples catastrophic topological
   failure (missing/bridged via, ~Q) from conditional contour degradation
   (d_inf > tau | Q) over a nested nanometer grid tau in {13..20} nm with
   guaranteed non-crossing monotonicity via cumulative softplus decrements,
   plus auxiliary nanometer boundary-distance regression.
3. Exact Law-of-Total-Probability Hazard Scoring:
   H(G; tau) = softplus(z_topo(G)) + softplus(z_edge(G; tau)) = -log P(Pass at tau),
   enabling zero-retraining risk ranking across arbitrary tolerance specifications
   without probability saturation ties or cross-tolerance monotonicity violations.
"""
from __future__ import annotations

import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .deterministic_gnn import DeterministicViaLayoutGNN, reduce_max, reduce_mean

TOLERANCE_GRID_NM = (13, 14, 15, 16, 17, 18, 19, 20)
AMBIT_NORM_THRESHOLD = 142.0 / 2048.0 + 1e-7


def split_ambit_relations(edge_type: torch.Tensor, edge_attr: torch.Tensor) -> torch.Tensor:
    """Split G3 inter-rectangle edges (type 1) into optical-ambit (1) vs long-range (2)."""
    dist_norm = edge_attr[:, 0]
    long_range = (edge_type == 1) & (dist_norm > AMBIT_NORM_THRESHOLD)
    return torch.where(long_range, torch.full_like(edge_type, 2), edge_type)


class PhysicsDecomposedGNN(nn.Module):
    """4-layer 3-relation ambit-aware GNN with monotonic dual-physics hazard head."""

    def __init__(
        self,
        seed: int,
        prior_topo_logit: float = -2.2,
        prior_edge_logits: list[float] | None = None,
        ambit_split: bool = True,
        dropout: float = 0.25,
    ):
        super().__init__()
        self.ambit_split = ambit_split
        num_rel = 3 if ambit_split else 2
        self.num_tolerances = len(TOLERANCE_GRID_NM)

        torch.manual_seed(seed)
        backbone = DeterministicViaLayoutGNN(
            in_channels=12,
            edge_channels=3,
            num_relations=num_rel,
            hidden_channels=64,
            out_channels=2,
            heads=1,
        )
        self.encoder = backbone.encoder

        if prior_edge_logits is None:
            prior_edge_logits = [3.5, 2.5, 1.6, 0.8, 0.0, -0.7, -1.3, -1.9]
        assert len(prior_edge_logits) == self.num_tolerances

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed + 10000)
            self.trunk = nn.Sequential(
                nn.Linear(128, 64),
                nn.BatchNorm1d(64),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            nn.init.xavier_uniform_(self.trunk[0].weight)
            nn.init.zeros_(self.trunk[0].bias)

            # Branch 1: Catastrophic topological failure logit z_topo
            self.topo_head = nn.Linear(64, 1)
            nn.init.xavier_uniform_(self.topo_head.weight)
            nn.init.constant_(self.topo_head.bias, float(prior_topo_logit))

            # Branch 2a: Monotonic cumulative exceedance logits across TOLERANCE_GRID_NM
            # z_edge(tau_0) = anchor; z_edge(tau_k) = anchor - sum_{m=1..k} softplus(delta_m)
            self.edge_anchor = nn.Linear(64, 1)
            self.edge_deltas = nn.Linear(64, self.num_tolerances - 1)
            nn.init.xavier_uniform_(self.edge_anchor.weight)
            nn.init.constant_(self.edge_anchor.bias, float(prior_edge_logits[0]))
            nn.init.xavier_uniform_(self.edge_deltas.weight)
            # Initialize softplus(b_m) to match empirical prior gaps between adjacent tolerances
            init_gaps = []
            for m in range(self.num_tolerances - 1):
                gap = max(0.15, float(prior_edge_logits[m] - prior_edge_logits[m + 1]))
                init_gaps.append(math.log(math.expm1(gap)))
            with torch.no_grad():
                self.edge_deltas.bias.copy_(torch.tensor(init_gaps, dtype=torch.float32))

            # Branch 2b: Auxiliary continuous nanometer boundary distance head (d_hat >= 11.0 nm)
            self.dist_head = nn.Linear(64, 1)
            nn.init.xavier_uniform_(self.dist_head.weight)
            nn.init.constant_(self.dist_head.bias, math.log(math.expm1(5.5)))  # ~16.5 nm initial mean

        k_minus_1 = self.num_tolerances - 1
        self.register_buffer("cum_mat", torch.triu(torch.ones(k_minus_1, k_minus_1, dtype=torch.float32)))

    def forward_heads(self, batch) -> dict[str, torch.Tensor]:
        x, edge_attr = batch.x, batch.edge_attr
        edge_type = (
            split_ambit_relations(batch.edge_type, edge_attr)
            if self.ambit_split
            else batch.edge_type
        )
        for layer in self.encoder:
            x, edge_attr = layer(x, batch.edge_index, edge_type, edge_attr)

        pooled = torch.cat((reduce_max(x, batch.batch), reduce_mean(x, batch.batch)), dim=1)
        h = self.trunk(pooled)

        z_topo = self.topo_head(h).squeeze(-1)  # [B]
        anchor = self.edge_anchor(h)  # [B, 1]
        decrements = F.softplus(self.edge_deltas(h))  # [B, K-1] > 0
        cum_dec = decrements @ self.cum_mat  # [B, K-1], deterministic cumulative sum!
        z_edge = torch.cat((anchor, anchor - cum_dec), dim=1)  # [B, K], strictly non-increasing!

        h_topo = F.softplus(z_topo)  # [B], -log P(topo pass)
        h_edge = F.softplus(z_edge)  # [B, K], -log P(d <= tau_k | topo pass)
        hazard = h_topo.unsqueeze(1) + h_edge  # [B, K], exact -log P(overall pass at tau_k)
        d_hat_nm = 11.0 + F.softplus(self.dist_head(h).squeeze(-1))  # [B], continuous nm prediction

        return {
            "z_topo": z_topo,
            "z_edge": z_edge,
            "h_topo": h_topo,
            "h_edge": h_edge,
            "hazard": hazard,
            "d_hat_nm": d_hat_nm,
        }


def compute_empirical_priors(train_ids: list[str], phys_meta: dict[str, dict]) -> tuple[float, list[float]]:
    """Compute FIT-only empirical log-odds for initialization (no validation leakage)."""
    n_total = len(train_ids)
    n_topo_fail = sum(0 if phys_meta[i]["topology_pass"] else 1 for i in train_ids)
    p_topo = np.clip(n_topo_fail / max(1, n_total), 0.01, 0.99)
    prior_topo = float(math.log(p_topo / (1.0 - p_topo)))

    valid_d = [phys_meta[i]["distance_nm"] for i in train_ids if phys_meta[i]["topology_pass"]]
    prior_edges = []
    for tau in TOLERANCE_GRID_NM:
        p_exc = np.clip(sum(d > tau for d in valid_d) / max(1, len(valid_d)), 0.02, 0.98)
        prior_edges.append(float(math.log(p_exc / (1.0 - p_exc))))
    return prior_topo, prior_edges


def stratified_physical_draws(
    train_ids: list[str],
    phys_meta: dict[str, dict],
    seed: int,
    steps: int = 600,
    batch_size: int = 64,
) -> tuple[list[list[str]], dict[str, float]]:
    """Tolerance-agnostic 4-stratum physical sampler + exact population importance weights.

    Strata (defined purely by physical regime, never privileging a single spec cutoff):
      S0: topology_pass and distance_nm <= 14  (safe interior contour)
      S1: topology_pass and 15 <= distance_nm <= 16  (borderline transition band)
      S2: topology_pass and distance_nm >= 17  (pronounced contour error)
      S3: not topology_pass  (catastrophic missing/merged via)
    """
    assert batch_size % 4 == 0
    per_stratum = batch_size // 4
    strata: list[list[str]] = [[], [], [], []]
    for sid in train_ids:
        m = phys_meta[sid]
        if not m["topology_pass"]:
            strata[3].append(sid)
        elif m["distance_nm"] <= 14.0:
            strata[0].append(sid)
        elif m["distance_nm"] <= 16.0:
            strata[1].append(sid)
        else:
            strata[2].append(sid)

    if any(len(s) == 0 for s in strata):
        raise ValueError(f"Empty physical stratum in training pool: {[len(s) for s in strata]}")

    n_total = float(len(train_ids))
    # Importance weight w_i = P_population(S_k) / P_batch(S_k) = (|S_k|/N) / (1/4) = 4 * |S_k| / N
    sample_weights: dict[str, float] = {}
    for s_list in strata:
        w = 4.0 * len(s_list) / n_total
        for sid in s_list:
            sample_weights[sid] = w

    rng = np.random.default_rng(seed)
    draws: list[list[str]] = []
    for _ in range(steps):
        picked = np.concatenate([rng.choice(s_list, per_stratum, replace=True) for s_list in strata])
        draws.append(picked[rng.permutation(batch_size)].tolist())
    return draws, sample_weights


def balanced_bce_with_logits(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Class-balanced BCE robust to extreme threshold ratios."""
    pos_mask = targets > 0.5
    neg_mask = ~pos_mask
    loss = logits.sum() * 0.0
    if pos_mask.any() and neg_mask.any():
        loss_pos = F.binary_cross_entropy_with_logits(logits[pos_mask], targets[pos_mask])
        loss_neg = F.binary_cross_entropy_with_logits(logits[neg_mask], targets[neg_mask])
        return 0.5 * (loss_pos + loss_neg)
    return F.binary_cross_entropy_with_logits(logits, targets)


def hazard_survival_nll(hazard: torch.Tensor, y_fail: torch.Tensor) -> torch.Tensor:
    """Exact negative log-likelihood on survival hazard H = -log P(Pass).

    If y_fail == 0 (Pass): -log P(Pass) = H
    If y_fail == 1 (Fail): -log(1 - exp(-H))
    Balanced 50/50 across passing and failing subsets at each tolerance.
    """
    h_clamped = hazard.clamp(min=1e-6, max=30.0)
    nll_pass = h_clamped
    nll_fail = -torch.log(-torch.expm1(-h_clamped))
    pos = y_fail > 0.5
    neg = ~pos
    if pos.any() and neg.any():
        return 0.5 * (nll_fail[pos].mean() + nll_pass[neg].mean())
    return torch.where(pos, nll_fail, nll_pass).mean()


def pd_gnn_loss(
    out: dict[str, torch.Tensor],
    topo_fail: torch.Tensor,
    dist_nm: torch.Tensor,
    imp_weights: torch.Tensor,
    tail_weight: float = 0.0,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Composite physics-decomposed training objective."""
    # 1. Importance-weighted population-calibrated component BCEs (preserves Bayes priors!)
    w_norm = imp_weights / imp_weights.mean().clamp_min(1e-8)
    loss_topo = (
        F.binary_cross_entropy_with_logits(out["z_topo"], topo_fail.float(), reduction="none") * w_norm
    ).mean()

    topo_pass_mask = topo_fail == 0
    if topo_pass_mask.any():
        d_valid = dist_nm[topo_pass_mask]
        w_valid = w_norm[topo_pass_mask]
        w_valid = w_valid / w_valid.mean().clamp_min(1e-8)
        z_edge_valid = out["z_edge"][topo_pass_mask]  # [B_valid, K]
        taus = d_valid.new_tensor(TOLERANCE_GRID_NM).unsqueeze(0)  # [1, K]
        y_exc = (d_valid.unsqueeze(1) > taus).float()  # [B_valid, K]
        bce_mat = F.binary_cross_entropy_with_logits(z_edge_valid, y_exc, reduction="none")
        loss_edge = (bce_mat.mean(dim=1) * w_valid).mean()

        # Auxiliary continuous nanometer Huber regression (clamped at 25 nm to resist outliers)
        d_target = d_valid.clamp(min=11.0, max=25.0)
        loss_dist = (
            F.huber_loss(out["d_hat_nm"][topo_pass_mask], d_target, reduction="none", delta=2.0) * w_valid
        ).mean() * 0.1
    else:
        loss_edge = out["z_edge"].sum() * 0.0
        loss_dist = out["d_hat_nm"].sum() * 0.0

    # 2. Direct composite survival NLL across core screening tolerances {14, 15, 16, 17} nm
    core_indices = (1, 2, 3, 4)  # corresponds to 14, 15, 16, 17 nm in TOLERANCE_GRID_NM
    loss_surv = out["hazard"].sum() * 0.0
    loss_tail = out["hazard"].sum() * 0.0
    for idx in core_indices:
        tau = float(TOLERANCE_GRID_NM[idx])
        y_f = ((topo_fail == 1) | (dist_nm > tau)).float()
        h_k = out["hazard"][:, idx]
        loss_surv = loss_surv + 0.25 * hazard_survival_nll(h_k, y_f)

        if tail_weight > 0.0:
            pos_h = h_k[y_f > 0.5]
            neg_h = h_k[y_f <= 0.5]
            if len(pos_h) > 0 and len(neg_h) > 0:
                k_low = max(1, math.ceil(0.10 * len(pos_h)))
                bottom_pos = torch.topk(pos_h, k_low, largest=False, sorted=True).values
                margin_viol = F.softplus(0.5 + neg_h.unsqueeze(1) - bottom_pos.unsqueeze(0)).mean()
                loss_tail = loss_tail + 0.25 * margin_viol

    total = loss_topo + loss_edge + 0.5 * loss_surv + loss_dist + tail_weight * loss_tail
    parts = {
        "total": float(total.detach()),
        "topo": float(loss_topo.detach()),
        "edge": float(loss_edge.detach()),
        "surv": float(loss_surv.detach()),
        "dist": float(loss_dist.detach()),
        "tail": float(loss_tail.detach()),
    }
    return total, parts
