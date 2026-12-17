"""Bounded pointwise 11 -> 64 -> 64 -> 2 MLP residual corrector (5,058 parameters),
matching `vcc_wt_tether/scripts/delta_denoiser_q81.py` (`Tether-v1` cos+mag & `Tether-v2` WMSE-pb + exclude-own).
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
import torch.nn as nn

from .pool import LibraryTable
from .score import wmse_pb_weights

NF = 11

# Registered same-line pairs excluded from acting as sources for one another (stage_b_fits.py:29, q81.py:645-649).
DEFAULT_SAME_LINE_PAIRS: tuple[tuple[str, str], ...] = (
    ("H1", "H1R"),
    ("CD4_Rest", "CD4_8h"),
    ("CD4_Rest", "CD4_48h"),
    ("CD4_8h", "CD4_48h"),
)


def rank01(x: np.ndarray) -> np.ndarray:
    """Rank-normalize a 1D vector into [0, 1] (delta_denoiser_q81.py:59-60)."""
    x = np.asarray(x)
    r = np.empty(len(x), dtype=np.float64)
    r[np.argsort(x)] = np.arange(len(x), dtype=np.float64)
    return r / max(len(x) - 1, 1)


def compute_features(
    libs: Sequence[LibraryTable],
    dest_basal_cpm: np.ndarray,
    target: str,
    gate: np.ndarray,
    dest_blind_lb: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """Compute the exact 11 per-gene features X[G, 11], pooled[G], and gate mask[G].

    Feature order (delta_denoiser_q81.py:302-308):
      0: pooled (skip connection; stays raw in standardization)
      1: n (number of sources measuring gene g)
      2: agree (|mean(sign(delta))| * sqrt(max(n, 1)))
      3: spread (cross-source SD across measuring sources)
      4: pct (rank01(|pooled|))
      5: dest_logb (log1p(dest_basal_cpm), or training-mean logb if blind)
      6: dest_rk (rank01(dest_logb))
      7: src_logb_mean (mean log1p(source basal) over measuring sources)
      8: basal_diff (dest_logb - src_logb_mean)
      9: src_resp_mean (mean log1p(mean |delta|) over measuring sources)
     10: log1p_ap (log1p(|pooled|))
    """
    have = [L for L in libs if target in L.all_idx]
    if not have:
        return None

    G = len(have[0].sd)
    acc = np.zeros(G, dtype=np.float64)
    wsum = np.zeros(G, dtype=np.float64)
    sgn = np.zeros(G, dtype=np.float64)
    sq = np.zeros(G, dtype=np.float64)
    n = np.zeros(G, dtype=np.float64)
    rsum = np.zeros(G, dtype=np.float64)
    bsum = np.zeros(G, dtype=np.float64)

    for L in have:
        row = L.all_row[L.all_idx[target]].astype(np.float64)
        a = L.avail.astype(np.float64)
        resp_s = L.resp.astype(np.float64)
        logb_s = np.log1p(np.asarray(L.basal_cpm, dtype=np.float32)).astype(np.float32).astype(np.float64)
        acc += row * a
        wsum += a
        sgn += np.sign(row) * a
        sq += (row * row) * a
        n += a
        rsum += resp_s * a
        bsum += logb_s * a

    pooled = np.divide(acc, wsum, out=np.zeros(G), where=wsum > 0)
    var = np.divide(sq, n, out=np.zeros(G), where=n > 0) - pooled ** 2
    spread = np.sqrt(np.maximum(var, 0.0))
    agree = np.abs(np.divide(sgn, n, out=np.zeros(G), where=n > 0)) * np.sqrt(np.maximum(n, 1.0))
    ap = np.abs(pooled)
    pct = rank01(ap)

    if dest_blind_lb is not None:
        dlb32 = np.asarray(dest_blind_lb, dtype=np.float32)
    else:
        dlb32 = np.log1p(np.asarray(dest_basal_cpm, dtype=np.float32)).astype(np.float32)
    dlb = dlb32.astype(np.float64)
    drk = rank01(dlb32).astype(np.float32).astype(np.float64)
    slb = np.divide(bsum, n, out=np.zeros(G), where=n > 0)
    resp = np.divide(rsum, n, out=np.zeros(G), where=n > 0)

    X = np.column_stack([
        pooled,
        n,
        agree,
        spread,
        pct,
        dlb,
        drk,
        slb,
        dlb - slb,
        resp,
        np.log1p(ap),
    ]).astype(np.float32)
    mask = (n > 0) & np.asarray(gate, dtype=bool)
    return X, pooled.astype(np.float32), mask


class Denoiser(nn.Module):
    """Pointwise 11 -> 64 -> 64 -> 2 bounded MLP residual corrector (5,058 parameters).

    Zero dropout, zero weight decay, zero gradient clipping; initialized exactly at identity
    (`gain = 1.0`, `resid = 0.0`), with multiplicative gain bounded in
    `[1 / (1 + gain_band), 1 + gain_band]` (`[0.80, 1.25]` for `gain_band = 0.25`)
    and additive residual bounded in `[-resid_cap, +resid_cap]` (`[-0.10, +0.10]`).
    """

    def __init__(self, nf: int = NF, h: int = 64, gain_band: float = 0.25, resid_cap: float = 0.10):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(nf, h),
            nn.GELU(),
            nn.Linear(h, h),
            nn.GELU(),
            nn.Linear(h, 2),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)
        self.gain_band = float(gain_band)
        self.resid_cap = float(resid_cap)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        o = self.net(x)
        if self.gain_band > 0.0:
            gain = torch.exp(torch.tanh(o[..., 0]) * float(np.log1p(self.gain_band)))
        else:
            gain = torch.nn.functional.softplus(o[..., 0] + 0.5413)
        resid = self.resid_cap * torch.tanh(o[..., 1])
        return x[..., 0] * gain + resid


def wmse_pb_torch_loss(out: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """WMSE-pb training loss (delta_denoiser_q81.py:54-56)."""
    return (w * (out - y) ** 2).sum(dim=-1).mean()


def cos_mag_torch_loss(
    out: torch.Tensor,
    y: torch.Tensor,
    mask: torch.Tensor,
    lam: float = 0.3,
    norm_target: float = 1.0,
) -> torch.Tensor:
    """Legacy Tether-v1 cosine + magnitude loss (delta_denoiser_q81.py:492-495)."""
    a = out * mask
    b = y * mask
    cos = (a * b).sum(dim=-1) / (a.norm(dim=-1) * b.norm(dim=-1) + 1e-8)
    mag = ((a.norm(dim=-1) - norm_target * b.norm(dim=-1)) / (b.norm(dim=-1) + 1e-6)) ** 2
    return (1.0 - cos).mean() + lam * mag.mean()


@dataclass
class CorrectorBundle:
    """Fitted bounded MLP corrector + feature standardization + metadata."""

    model: Denoiser
    feat_mu: np.ndarray
    feat_sd: np.ndarray
    gain_band: float
    resid_cap: float
    train_loss: str
    exclude_own: bool
    blind_dest: bool = False
    dest_blind_lb: np.ndarray | None = None

    def save(self, path: Path) -> None:
        """Save checkpoint in the registered `delta_denoiser_q81.py:891-901` & `freeze.py:217` schema
        (plus an optional top-level `dest_blind_lb` array when `blind_dest=True`)."""
        if self.blind_dest and self.dest_blind_lb is None:
            raise ValueError("Cannot save a blind_dest=True checkpoint without dest_blind_lb.")
        if not self.blind_dest and self.dest_blind_lb is not None:
            raise ValueError("Cannot save a blind_dest=False checkpoint with dest_blind_lb set.")
        path.parent.mkdir(parents=True, exist_ok=True)
        h_dim = int(self.model.net[0].out_features)
        nf_dim = int(self.model.net[0].in_features)
        torch.save(
            {
                "state_dict": {k: v.detach().cpu() for k, v in self.model.state_dict().items()},
                "feat_mu": np.asarray(self.feat_mu, dtype=np.float32),
                "feat_sd": np.asarray(self.feat_sd, dtype=np.float32),
                "nf": nf_dim,
                "h": h_dim,
                "gain_band": float(self.gain_band),
                "resid_cap": float(self.resid_cap),
                "gain_zero": False,
                "src_enc": False,
                "dest_blind_lb": self.dest_blind_lb,
                "args": {
                    "gain_band": float(self.gain_band),
                    "resid_cap": float(self.resid_cap),
                    "train_loss": self.train_loss,
                    "exclude_own": bool(self.exclude_own),
                    "blind_dest": bool(self.blind_dest),
                },
            },
            path,
        )

    @classmethod
    def load(
        cls,
        path: Path,
        map_location: str = "cpu",
        dest_blind_lb: np.ndarray | None = None,
    ) -> "CorrectorBundle":
        """Load a registered `delta_denoiser_q81.py` (`state_dict`) or legacy prototype (`state`) checkpoint.

        Rejects checkpoints requiring unsupported architecture or pooling variants (`gain_zero`, `src_enc`,
        `lowexpr_features`, `gain_zero_outside`, non-default `pool_*`, or `nf != 11`) and rejects
        `blind_dest=True` checkpoints when no `dest_blind_lb` vector is stored or supplied.
        """
        ck = torch.load(path, map_location=map_location, weights_only=False)
        args = ck.get("args") or {}
        nf = int(ck.get("nf", NF))
        if nf != NF:
            raise ValueError(f"{path}: unsupported checkpoint nf={nf} (only nf={NF} is supported)")
        if bool(ck.get("gain_zero", False)) or bool(args.get("gain_zero", False)):
            raise ValueError(f"{path}: unsupported checkpoint option gain_zero=True")
        if bool(ck.get("src_enc", False)) or bool(args.get("src_enc", False)):
            raise ValueError(f"{path}: unsupported checkpoint option src_enc=True")
        if bool(args.get("lowexpr_features", False)):
            raise ValueError(f"{path}: unsupported checkpoint option lowexpr_features=True")
        if bool(args.get("gain_zero_outside", False)):
            raise ValueError(f"{path}: unsupported checkpoint option gain_zero_outside=True")
        if args.get("train_gate", "union") != "union":
            raise ValueError(f"{path}: unsupported checkpoint train_gate={args.get('train_gate')!r}")
        for pool_key in ("pool_weights", "pool_groups", "pool_rule", "pool_sim_json", "pool_cd4_counts"):
            if args.get(pool_key):
                raise ValueError(f"{path}: unsupported checkpoint pooling option {pool_key}={args[pool_key]!r}")
        if float(args.get("pool_basal_tau", 0.0) or 0.0) != 0.0:
            raise ValueError(f"{path}: unsupported checkpoint option pool_basal_tau={args['pool_basal_tau']!r}")

        blind_dest = bool(args.get("blind_dest", False))
        stored_blind_lb = ck.get("dest_blind_lb")
        if not blind_dest:
            if dest_blind_lb is not None or stored_blind_lb is not None:
                raise ValueError(
                    f"{path}: non-blind checkpoint (blind_dest=False) cannot be loaded with dest_blind_lb; "
                    "refusing to run a non-blind model on blind features."
                )
            resolved_blind_lb = None
        else:
            if stored_blind_lb is not None and dest_blind_lb is not None:
                a_lb = np.asarray(stored_blind_lb, dtype=np.float32)
                b_lb = np.asarray(dest_blind_lb, dtype=np.float32)
                if not np.array_equal(a_lb, b_lb):
                    raise ValueError(
                        f"{path}: supplied dest_blind_lb differs from checkpoint's stored dest_blind_lb."
                    )
                resolved_blind_lb = a_lb
            else:
                resolved_blind_lb = dest_blind_lb if dest_blind_lb is not None else stored_blind_lb
            if resolved_blind_lb is None:
                raise ValueError(
                    f"{path}: blind_dest=True checkpoint has no stored dest_blind_lb; "
                    "refusing to run silently with live destination controls (supply dest_blind_lb explicitly)."
                )

        h = int(ck.get("h", 64))
        gain_band = float(ck["gain_band"] if "gain_band" in ck else args.get("gain_band", 0.25))
        resid_cap = float(ck["resid_cap"] if "resid_cap" in ck else args.get("resid_cap", 0.10))
        state = ck["state_dict"] if "state_dict" in ck else ck["state"]
        model = Denoiser(nf=nf, h=h, gain_band=gain_band, resid_cap=resid_cap)
        model.load_state_dict(state)
        model.eval()
        return cls(
            model=model,
            feat_mu=np.asarray(ck["feat_mu"], dtype=np.float32),
            feat_sd=np.asarray(ck["feat_sd"], dtype=np.float32),
            gain_band=gain_band,
            resid_cap=resid_cap,
            train_loss=str(args.get("train_loss", "cos")),
            exclude_own=bool(args.get("exclude_own", False)),
            blind_dest=blind_dest,
            dest_blind_lb=None if resolved_blind_lb is None else np.asarray(resolved_blind_lb, dtype=np.float32),
        )


def fit_corrector(
    train_libs: Sequence[LibraryTable],
    gate: np.ndarray,
    genes: Sequence[str],
    train_loss: str = "wmse",
    exclude_own: bool = True,
    gain_band: float = 0.25,
    resid_cap: float = 0.10,
    lam: float = 0.3,
    norm_target: float = 1.0,
    epochs: int = 6,
    lr: float = 2e-3,
    batch_size: int = 32,
    train_perts: int = 600,
    seed: int = 0,
    same_line_pairs: Sequence[tuple[str, str]] | None = DEFAULT_SAME_LINE_PAIRS,
    same_study_exclude: bool = False,
    own_alias: Mapping[str, str] | None = None,
    blind_dest: bool = False,
    device: str = "cpu",
) -> CorrectorBundle:
    """Fit the exact 5,058-parameter bounded pointwise MLP corrector (Adam lr=2e-3, 6 epochs)."""
    if train_loss not in ("wmse", "cos"):
        raise ValueError(f"train_loss must be 'wmse' or 'cos', got {train_loss!r}")

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gate_bool = np.asarray(gate, dtype=bool)
    gpos = {g: i for i, g in enumerate(genes)}

    same_map: dict[str, set[str]] = {}
    for x, y in (same_line_pairs or ()):
        same_map.setdefault(str(x), set()).add(str(y))
        same_map.setdefault(str(y), set()).add(str(x))

    dest_blind_lb: np.ndarray | None = None
    if blind_dest:
        num = np.zeros(len(genes), dtype=np.float64)
        den = np.zeros(len(genes), dtype=np.float64)
        for L in train_libs:
            av = L.avail.astype(np.float64)
            num += av * np.log1p(np.asarray(L.basal_cpm, dtype=np.float32)).astype(np.float32)
            den += av
        dest_blind_lb = np.divide(num, den, out=np.zeros_like(num), where=den > 0).astype(np.float32)

    train_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray, str, str]] = []
    ctx_indices: dict[str, list[int]] = {}
    lib_by_name = {L.name: L for L in train_libs}

    for dest_lib in train_libs:
        blocked = same_map.get(dest_lib.name, set())
        srcs = [
            L
            for L in train_libs
            if L.name != dest_lib.name
            and L.name not in blocked
            and (not same_study_exclude or L.study != dest_lib.study)
        ]
        if not srcs:
            continue
        perts = list(dest_lib.all_idx)
        rng.shuffle(perts)
        start_idx = len(train_rows)
        for p in perts[:train_perts]:
            feat = compute_features(srcs, dest_lib.basal_cpm, p, gate_bool, dest_blind_lb=dest_blind_lb)
            if feat is None:
                continue
            X, _pooled, m = feat
            y = dest_lib.all_row[dest_lib.all_idx[p]].astype(np.float32)
            mw = (m & dest_lib.avail).astype(np.float32)
            if exclude_own:
                j = gpos.get(p)
                if j is None and own_alias and p in own_alias:
                    j = gpos.get(own_alias[p])
                if j is not None:
                    mw[j] = 0.0
            train_rows.append((X, y, mw, dest_lib.name, p))
        ctx_indices[dest_lib.name] = list(range(start_idx, len(train_rows)))

    if not train_rows:
        raise ValueError("No valid training rows could be constructed from train_libs.")

    # Compute WMSE-pb weights per training context from its own training targets (delta_denoiser_q81.py:47-51).
    q81_w: list[np.ndarray] | None = None
    if train_loss == "wmse":
        q81_w = [np.zeros(len(genes), dtype=np.float32) for _ in train_rows]
        for cname, idxs in ctx_indices.items():
            if not idxs:
                continue
            L = lib_by_name[cname]
            Y_c = np.stack([train_rows[j][1] for j in idxs], axis=0).astype(np.float64) * float(L.scale)
            M_c = np.stack([train_rows[j][2] > 0 for j in idxs], axis=0) & (L.basal_cpm[None, :] >= 5.0)
            W_c = wmse_pb_weights(Y_c, M_c).astype(np.float32)
            for k, j in enumerate(idxs):
                q81_w[j] = W_c[k]

    # Feature standardization (skip column 0 stays raw; delta_denoiser_q81.py:782-784).
    stride_rows = train_rows[::5] if len(train_rows) >= 5 else train_rows
    samp = np.concatenate([r[0][::7] if r[0].shape[0] >= 7 else r[0] for r in stride_rows], axis=0)
    mu = samp.mean(axis=0).astype(np.float32)
    sd = (samp.std(axis=0) + 1e-6).astype(np.float32)
    mu[0] = 0.0
    sd[0] = 1.0

    model = Denoiser(nf=NF, h=64, gain_band=gain_band, resid_cap=resid_cap).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    n_train = len(train_rows)
    model.train()
    for _epoch in range(epochs):
        order = rng.permutation(n_train)
        for s0 in range(0, n_train, batch_size):
            batch_ids = order[s0 : s0 + batch_size]
            Xb = torch.tensor(
                np.stack([(train_rows[j][0] - mu) / sd for j in batch_ids], axis=0),
                dtype=torch.float32,
                device=device,
            )
            yb = torch.tensor(
                np.stack([train_rows[j][1] for j in batch_ids], axis=0),
                dtype=torch.float32,
                device=device,
            )
            optimizer.zero_grad()
            out = model(Xb)
            if train_loss == "wmse":
                assert q81_w is not None
                wb = torch.tensor(
                    np.stack([q81_w[j] for j in batch_ids], axis=0),
                    dtype=torch.float32,
                    device=device,
                )
                loss = wmse_pb_torch_loss(out, yb, wb)
            else:
                mb = torch.tensor(
                    np.stack([train_rows[j][2] for j in batch_ids], axis=0),
                    dtype=torch.float32,
                    device=device,
                )
                loss = cos_mag_torch_loss(out, yb, mb, lam=lam, norm_target=norm_target)
            loss.backward()
            optimizer.step()

    model.eval()
    return CorrectorBundle(
        model=model.to("cpu"),
        feat_mu=mu,
        feat_sd=sd,
        gain_band=gain_band,
        resid_cap=resid_cap,
        train_loss=train_loss,
        exclude_own=exclude_own,
        blind_dest=blind_dest,
        dest_blind_lb=dest_blind_lb,
    )


@torch.no_grad()
def predict_corrector(
    bundle: CorrectorBundle,
    libs: Sequence[LibraryTable],
    dest_basal_cpm: np.ndarray,
    target: str,
    gate: np.ndarray,
) -> np.ndarray:
    """Predict `delta_full` (float32, library units across all measured genes) for one target."""
    feat = compute_features(libs, dest_basal_cpm, target, gate, dest_blind_lb=bundle.dest_blind_lb)
    if feat is None:
        raise KeyError(f"target {target!r} is absent from all provided library tables")
    X, _pooled, _mask = feat
    has_src = X[:, 1] > 0.0
    X_std = (X - bundle.feat_mu) / bundle.feat_sd
    xt = torch.from_numpy(X_std[None, :, :])
    out = bundle.model(xt)[0].cpu().numpy().astype(np.float64)
    return np.where(has_src, out, 0.0)
