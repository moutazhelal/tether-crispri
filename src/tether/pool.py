"""Core source pooling, centering, scale normalization, Stouffer-z^2 evidence weights,
and RMS-preserving shrinkage matching frozen CPOOL / Tether-v1 / Tether-v2.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

CONTROL_LABELS = ("Non-Targeting", "non-targeting")
FLOOR_CPM = 2.0
G_CPM = 5.0
EPS = 1e-9
PRIOR_COUNTS = 0.0
DEFAULT_SD_FLOOR = 1e-6

# Exact 13-option shrinkage grid from stage_b_eval.py (Option 7 = (12.0, 0.05) in frozen A3 & V).
SHRINK_GRID: list[tuple[float, float] | None] = [None] + [
    (k, w0) for k in (3.0, 6.0, 12.0, 24.0) for w0 in (0.05, 0.15, 0.30)
]


@dataclass
class SourceTable:
    """Raw (uncentred) pseudobulk log2FC source table for one biological context."""

    name: str
    study: str
    targets: list[str]
    delta_raw: np.ndarray           # (n_targets, n_genes) float32/float64 uncentred log2FC
    n_cells: np.ndarray             # (n_targets,) float64/int
    basal_cpm: np.ndarray           # (n_genes,) float64 control CPM
    avail: np.ndarray               # (n_genes,) bool measured-gene mask
    mean_all: np.ndarray | None = None
    mean_abs: np.ndarray | None = None
    license_tier: str = "open"      # "open" (CC BY / MIT / CC0) or "academic-nc-sa" (Orion)
    idx: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.targets = [str(t) for t in self.targets]
        self.delta_raw = np.asarray(self.delta_raw, dtype=np.float32)
        self.n_cells = np.asarray(self.n_cells, dtype=np.float64)
        self.basal_cpm = np.asarray(self.basal_cpm, dtype=np.float64)
        self.avail = np.asarray(self.avail, dtype=bool)
        is_pert = np.array([t not in CONTROL_LABELS for t in self.targets], dtype=bool)
        pert_rows = self.delta_raw[is_pert] if is_pert.any() else self.delta_raw
        if self.mean_all is None:
            self.mean_all = pert_rows.mean(axis=0).astype(np.float64)
        else:
            self.mean_all = np.asarray(self.mean_all, dtype=np.float64)
        if self.mean_abs is None:
            self.mean_abs = np.abs(pert_rows).mean(axis=0).astype(np.float64)
        else:
            self.mean_abs = np.asarray(self.mean_abs, dtype=np.float64)
        self.idx = {t: i for i, t in enumerate(self.targets) if t not in CONTROL_LABELS}


@dataclass
class LibraryTable:
    """Centred, response-scale-normalized library table consumed by CPOOL and the residual corrector."""

    name: str
    study: str
    targets: list[str]
    row: np.ndarray                 # (n_perts, n_genes) float32 centred & scale-normalized delta
    sd: np.ndarray                  # (n_genes,) float64 per-gene robust noise SD (1.4826 * MAD)
    scale: float                    # response scale before normalization
    basal_cpm: np.ndarray           # (n_genes,) float64 control CPM
    avail: np.ndarray               # (n_genes,) bool
    gate: np.ndarray                # (n_genes,) bool training gate
    license_tier: str = "open"
    all_targets: list[str] | None = None
    all_row: np.ndarray | None = None
    resp: np.ndarray | None = None
    idx: dict[str, int] = field(init=False)
    all_idx: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        self.targets = [str(t) for t in self.targets]
        self.row = np.asarray(self.row, dtype=np.float32)
        self.sd = np.asarray(self.sd, dtype=np.float64)
        self.basal_cpm = np.asarray(self.basal_cpm, dtype=np.float64)
        self.avail = np.asarray(self.avail, dtype=bool)
        self.gate = np.asarray(self.gate, dtype=bool)
        self.idx = {t: i for i, t in enumerate(self.targets)}
        if self.all_targets is None:
            self.all_targets = list(self.targets)
        else:
            self.all_targets = [str(t) for t in self.all_targets]
        if self.all_row is None:
            self.all_row = self.row
        else:
            self.all_row = np.asarray(self.all_row, dtype=np.float32)
        if self.resp is None:
            self.resp = np.log1p(np.abs(self.all_row).mean(axis=0)).astype(np.float32)
        else:
            self.resp = np.asarray(self.resp, dtype=np.float32)
        self.all_idx = {t: i for i, t in enumerate(self.all_targets)}


def shrunk_cpm(
    sums: np.ndarray,
    ctrl: int,
    prior_counts: float = PRIOR_COUNTS,
) -> np.ndarray:
    """CPM after mixing `prior_counts` control-shaped counts into each perturbation's pool
    (matching vcc.deltas.shrunk_cpm)."""
    arr = np.asarray(sums, dtype=np.float64)
    ctrl_p = arr[ctrl] / max(float(arr[ctrl].sum()), EPS)
    pooled = arr + float(prior_counts) * ctrl_p[None, :]
    return pooled / np.maximum(pooled.sum(axis=1, keepdims=True), EPS) * 1e6


def counts_to_source_table(
    name: str,
    study: str,
    targets: Sequence[str],
    sums: np.ndarray,
    n_cells: np.ndarray,
    avail: np.ndarray | None = None,
    prior_counts: float = PRIOR_COUNTS,
    floor_cpm: float = FLOOR_CPM,
    license_tier: str = "open",
) -> SourceTable:
    """Convert raw pseudobulk count sums `(n_rows, n_genes)` into an uncentred log2FC SourceTable
    (matching vcc.deltas.load_line's counts path with shrink=False)."""
    target_list = [str(t) for t in targets]
    ctrl = next((i for i, t in enumerate(target_list) if t in CONTROL_LABELS), None)
    if ctrl is None:
        raise ValueError(f"{name}: no non-targeting control row among {len(target_list)} labels")
    sums_arr = np.asarray(sums, dtype=np.float64)
    n_genes = sums_arr.shape[1]
    avail_mask = np.ones(n_genes, dtype=bool) if avail is None else np.asarray(avail, dtype=bool)
    cpm = shrunk_cpm(sums_arr, ctrl, prior_counts=prior_counts)
    basal = cpm[ctrl].astype(np.float32)
    delta = np.log2((cpm + float(floor_cpm)) / (cpm[ctrl] + float(floor_cpm))).astype(np.float32)
    delta[:, ~avail_mask] = 0.0
    return SourceTable(
        name=name,
        study=study,
        targets=target_list,
        delta_raw=delta,
        n_cells=np.asarray(n_cells, dtype=np.float64),
        basal_cpm=basal.astype(np.float64),
        avail=avail_mask,
        license_tier=license_tier,
    )


_HDF5_MAGIC = b"\x89HDF\r\n\x1a\n"
_HDF5_SUPERBLOCK_OFFSETS = (0, 512, 1024, 2048, 4096, 8192, 16384, 32768, 65536)
_VALID_SOURCE_FORMATS = (None, "auto", "npz", "gwps")


def _is_hdf5_file(path: Path) -> bool:
    """Detect HDF5 superblock magic at offset 0 or valid HDF5 user-block offsets (512 * 2^k up to 64 KiB)."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as fh:
            for offset in _HDF5_SUPERBLOCK_OFFSETS:
                if offset + len(_HDF5_MAGIC) > size:
                    break
                fh.seek(offset)
                if fh.read(len(_HDF5_MAGIC)) == _HDF5_MAGIC:
                    return True
        return False
    except OSError:
        return False


def load_gwps_table(
    path: Path | str,
    genes: Sequence[str],
    name: str,
    study: str | None = None,
    prior_counts: float = PRIOR_COUNTS,
    floor_cpm: float = FLOOR_CPM,
    license_tier: str = "open",
) -> SourceTable:
    """Load a Replogle GWPS pseudobulk AnnData file onto `genes` (matching `vcc.deltas.load_gwps`)."""
    import anndata as ad

    p = Path(path)
    a = ad.read_h5ad(p)
    X = a.X.toarray().astype(np.float64) if hasattr(a.X, "toarray") else np.asarray(a.X, dtype=np.float64)
    labels = [str(o).split("_")[1] for o in a.obs_names]
    n = a.obs["num_cells_filtered"].to_numpy().astype(np.float64)
    n = np.where(np.isfinite(n), n, a.obs["num_cells_unfiltered"].to_numpy().astype(np.float64))
    n = np.nan_to_num(n, nan=0.0)

    gene_list = [str(g) for g in genes]
    pos = {g: i for i, g in enumerate(gene_list)}
    src_idx: list[int] = []
    dst_idx: list[int] = []
    seen: set[int] = set()
    for j, sym in enumerate((str(g) for g in a.var["gene_name"])):
        i = pos.get(sym)
        if i is not None and i not in seen:
            src_idx.append(j)
            dst_idx.append(i)
            seen.add(i)
    src_arr = np.asarray(src_idx, dtype=np.intp)
    dst_arr = np.asarray(dst_idx, dtype=np.intp)
    avail = np.zeros(len(gene_list), dtype=bool)
    avail[dst_arr] = True

    order: dict[str, int] = {}
    for t in labels:
        order.setdefault("non-targeting" if t in CONTROL_LABELS else t, len(order))
    acc = np.zeros((len(order), len(gene_list)), dtype=np.float64)
    cnt = np.zeros(len(order), dtype=np.float64)
    for row, (t, k) in enumerate(zip(labels, n)):
        r = order["non-targeting" if t in CONTROL_LABELS else t]
        acc[r, dst_arr] += X[row, src_arr] * k
        cnt[r] += k
    targets = list(order)
    if "non-targeting" not in targets:
        raise ValueError(f"{p}: no non-targeting control rows found among {len(targets)} guide-set symbols")
    ctrl = targets.index("non-targeting")

    cpm = shrunk_cpm(acc, ctrl, prior_counts=prior_counts)
    delta = np.log2((cpm + float(floor_cpm)) / (cpm[ctrl] + float(floor_cpm))).astype(np.float32)
    delta[:, ~avail] = 0.0
    if not np.isfinite(delta[:, avail]).all():
        n_bad = int((~np.isfinite(delta[:, avail])).sum())
        raise ValueError(f"{p}: {n_bad:,} non-finite log2 fold changes over measured genes — check cell counts")

    return SourceTable(
        name=name,
        study=study if study is not None else name,
        targets=targets,
        delta_raw=delta,
        n_cells=cnt,
        basal_cpm=cpm[ctrl].astype(np.float32).astype(np.float64),
        avail=avail,
        license_tier=license_tier,
    )


def load_source_table(
    path: Path | str,
    name: str,
    study: str | None = None,
    prior_counts: float = PRIOR_COUNTS,
    floor_cpm: float = FLOOR_CPM,
    license_tier: str = "open",
    genes: Sequence[str] | None = None,
    fmt: str | None = None,
) -> SourceTable:
    """Load a source archive containing precomputed `delta`/`y`, raw `sums`, or GWPS AnnData pseudobulk."""
    p = Path(path)
    if fmt not in _VALID_SOURCE_FORMATS:
        raise ValueError(
            f"{p}: unknown source format {fmt!r}; expected None, 'auto', 'npz', or 'gwps'"
        )
    if fmt == "gwps" or (fmt in (None, "auto") and _is_hdf5_file(p)):
        if genes is None:
            raise ValueError(f"{p}: loading a GWPS pseudobulk file requires passing canonical `genes`")
        return load_gwps_table(
            p,
            genes=genes,
            name=name,
            study=study,
            prior_counts=prior_counts,
            floor_cpm=floor_cpm,
            license_tier=license_tier,
        )
    d = np.load(p, allow_pickle=True)
    targets = [str(t) for t in d["targets"]]
    n_cells = d["n_cells"] if "n_cells" in d.files else d["n"]
    study_name = study if study is not None else name
    if "delta" in d.files or "y" in d.files:
        delta_raw = d["delta"] if "delta" in d.files else d["y"]
        basal = np.asarray(d["basal"], dtype=np.float32).astype(np.float64)
        avail = d["avail"].astype(bool) if "avail" in d.files else np.ones(basal.shape[0], dtype=bool)
        delta_arr = np.asarray(delta_raw, dtype=np.float32).copy()
        delta_arr[:, ~avail] = 0.0
        return SourceTable(
            name=name,
            study=study_name,
            targets=targets,
            delta_raw=delta_arr,
            n_cells=n_cells,
            basal_cpm=basal,
            avail=avail,
            license_tier=license_tier,
        )
    if "sums" in d.files:
        avail = d["avail"].astype(bool) if "avail" in d.files else None
        return counts_to_source_table(
            name=name,
            study=study_name,
            targets=targets,
            sums=d["sums"],
            n_cells=n_cells,
            avail=avail,
            prior_counts=prior_counts,
            floor_cpm=floor_cpm,
            license_tier=license_tier,
        )
    raise ValueError(f"{path}: expected 'delta', 'y', or 'sums' in archive keys {d.files}")


def cpm_gate(cell_counts, min_cpm: float = G_CPM) -> np.ndarray:
    """Boolean mask of genes with per-cell mean CPM strictly > `min_cpm` (vcc/data.py:85-100).

    Converts dense inputs to CSR float32 so dense and sparse paths are bit-identical to `Bundle.cpm_gate`.
    """
    if hasattr(cell_counts, "multiply"):
        X = cell_counts.astype(np.float32)
    else:
        from scipy import sparse as sp

        X = sp.csr_matrix(np.asarray(cell_counts, dtype=np.float32))
    lib = np.asarray(X.sum(axis=1)).ravel()[:, None]
    mean_cpm = np.asarray(X.multiply(1e6 / lib).mean(axis=0)).ravel()
    return np.asarray(mean_cpm > float(min_cpm), dtype=bool)


def union_cpm_gate(
    context_controls: Sequence | Mapping[str, object],
    min_cpm: float = G_CPM,
) -> np.ndarray:
    """Union of per-context `cpm_gate` masks across reference contexts (stage_b_eval.py:46-47)."""
    mats = list(context_controls.values()) if isinstance(context_controls, Mapping) else list(context_controls)
    if not mats:
        raise ValueError("union_cpm_gate requires at least one context control matrix")
    return np.logical_or.reduce([cpm_gate(X, min_cpm=min_cpm) for X in mats])


def response_scale(delta: np.ndarray, gate: np.ndarray | None = None) -> float:
    """Median over perturbations of the RMS log2FC across gated genes (deltas.py:157-167)."""
    d = np.asarray(delta)
    if gate is not None:
        d = d[:, np.asarray(gate, dtype=bool)]
    rms = np.sqrt(np.mean(np.square(d), axis=1))
    rms = rms[np.isfinite(rms) & (rms > 0)]
    return float(np.median(rms)) if rms.size else 1.0


def shrink_to_mean(
    delta: np.ndarray,
    n_cells: np.ndarray,
    n0: float | None = None,
) -> tuple[np.ndarray, float]:
    """Empirical-Bayes shrinkage toward across-perturbation mean with w = n / (n + n0)."""
    d = np.asarray(delta, dtype=np.float32)
    n = np.asarray(n_cells, dtype=np.float64)
    if n0 is None:
        n0 = float(np.median(n[n > 0])) if (n > 0).any() else 1.0
    w = (n / (n + n0)).astype(np.float32)[:, None]
    mean = d.mean(axis=0, keepdims=True)
    return (w * d + (1.0 - w) * mean).astype(np.float32), float(n0)


def robust_sd(
    delta: np.ndarray,
    avail: np.ndarray | None = None,
    max_rows: int = 4000,
    seed: int = 0,
    exact_frozen: bool = True,
    sd_floor: float = DEFAULT_SD_FLOOR,
    warn_small_sd: bool = True,
) -> np.ndarray:
    """Per-gene robust SD (1.4826 * MAD) across perturbations (s1_delta_transfer.py:523-541).

    Default (`exact_frozen=True`): matches the frozen operator with no lower floor, emitting a
    `RuntimeWarning` when any measured gene has `0 < sd < sd_floor` without modifying `sd` (preserving frozen parity).
    Opt-in (`exact_frozen=False`): warns and floors measured genes with `sd < sd_floor` to `sd_floor`.
    """
    n = delta.shape[0]
    if n > max_rows:
        idx = np.sort(np.random.default_rng(seed).choice(n, max_rows, replace=False))
        rows = delta[idx]
    else:
        rows = delta
    rows = np.asarray(rows, dtype=np.float32)
    med = np.median(rows, axis=0)
    sd = (1.4826 * np.median(np.abs(rows - med), axis=0)).astype(np.float64)

    if avail is not None:
        avail_mask = np.asarray(avail, dtype=bool)
        sd = np.where(avail_mask, sd, 0.0)
    else:
        avail_mask = np.ones(sd.shape[0], dtype=bool)

    if exact_frozen:
        if warn_small_sd:
            tiny_pos = avail_mask & (sd > 0.0) & (sd < sd_floor)
            n_tiny = int(tiny_pos.sum())
            if n_tiny > 0:
                warnings.warn(
                    f"robust_sd: {n_tiny} measured gene(s) had 0 < MAD-based SD < {sd_floor:g}; "
                    f"leaving sd unchanged for frozen parity (pass exact_frozen=False to floor).",
                    RuntimeWarning,
                    stacklevel=2,
                )
    else:
        near_zero = avail_mask & (sd < sd_floor)
        n_bad = int(near_zero.sum())
        if n_bad > 0:
            warnings.warn(
                f"robust_sd: {n_bad} measured gene(s) had MAD-based SD < {sd_floor:g}; "
                f"flooring to {sd_floor:g} to prevent z-score blowup (pass exact_frozen=True to keep unfloored).",
                RuntimeWarning,
                stacklevel=2,
            )
            sd = np.where(near_zero, sd_floor, sd)
    return sd


def build_library_table(
    src: SourceTable,
    gate: np.ndarray,
    shrink: bool = True,
    exact_frozen: bool = True,
    sd_floor: float = DEFAULT_SD_FLOOR,
    warn_small_sd: bool = True,
) -> LibraryTable:
    """Transform a raw SourceTable into centred, scale-normalized library units (stage_b_eval.py:59-64)."""
    dl = np.asarray(src.delta_raw, dtype=np.float32).copy()
    dl[:, ~src.avail] = 0.0
    if shrink:
        dl, _ = shrink_to_mean(dl, src.n_cells)
    dl = dl - dl.mean(axis=0, keepdims=True)
    gate_bool = np.asarray(gate, dtype=bool)
    sc = response_scale(dl, gate_bool & src.avail)
    dl = (dl / sc).astype(np.float32)
    resp = np.log1p(np.abs(dl).mean(axis=0)).astype(np.float32)
    sd = robust_sd(
        dl,
        src.avail,
        exact_frozen=exact_frozen,
        sd_floor=sd_floor,
        warn_small_sd=warn_small_sd,
    )
    is_pert = np.array([t not in CONTROL_LABELS for t in src.targets], dtype=bool)
    pert_targets = [t for t, keep in zip(src.targets, is_pert) if keep]
    pert_rows = dl if bool(is_pert.all()) else dl[is_pert]
    return LibraryTable(
        name=src.name,
        study=src.study,
        targets=pert_targets,
        row=pert_rows,
        sd=sd,
        scale=float(sc),
        basal_cpm=src.basal_cpm.copy(),
        avail=src.avail.copy(),
        gate=gate_bool.copy(),
        license_tier=src.license_tier,
        all_targets=list(src.targets),
        all_row=dl,
        resp=resp,
    )


def shared_part(sources: Sequence[SourceTable], target: str) -> np.ndarray:
    """Shared perturbation mean across sources measuring `target` (stage_b_eval.py:165-172)."""
    have = [s for s in sources if target in s.idx]
    if not have:
        raise KeyError(f"target {target!r} is absent from all provided sources")
    As = np.stack([s.avail for s in have]).astype(np.float64)
    Ms = np.stack([s.mean_all for s in have]).astype(np.float64)
    den = As.sum(axis=0)
    return np.divide((As * Ms).sum(axis=0), den, out=np.zeros_like(den), where=den > 0)


def b1a_pool(sources: Sequence[SourceTable], target: str) -> np.ndarray:
    """Equal-weight raw source mean MeanPool for `target` (stage_a.py:446)."""
    have = [s for s in sources if target in s.idx]
    if not have:
        raise KeyError(f"target {target!r} is absent from all provided sources")
    Ys = np.stack([s.delta_raw[s.idx[target]].astype(np.float64) for s in have])
    As = np.stack([s.avail for s in have]).astype(np.float64)
    den = As.sum(axis=0)
    return np.divide((As * Ys).sum(axis=0), den, out=np.zeros_like(den), where=den > 0)


def cpool_row(libs: Sequence[LibraryTable], target: str) -> np.ndarray:
    """Equal-weight centred, scale-normalized library pool row for `target` (stage_b_eval.py:156-160)."""
    have = [L for L in libs if target in L.idx]
    if not have:
        raise KeyError(f"target {target!r} is absent from all provided library tables")
    n_genes = len(have[0].sd)
    num = np.zeros(n_genes, dtype=np.float64)
    den = np.zeros(n_genes, dtype=np.float64)
    for L in have:
        num += L.avail * L.row[L.idx[target]].astype(np.float64)
        den += L.avail
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def evidence_weights(
    libs: Sequence[LibraryTable],
    target: str,
    kappa: float = 12.0,
    w0: float = 0.05,
    exact_frozen: bool = True,
    sd_floor: float = DEFAULT_SD_FLOOR,
    warn_small_sd: bool = True,
) -> np.ndarray:
    """Stouffer-z^2 evidence shrinkage weights (stage_b_eval.py:90-99):
        w_g = w0 + (1 - w0) * (z_g^2 / (z_g^2 + kappa)) * (k_g / (k_g + 1)).
    """
    have = [L for L in libs if target in L.idx]
    if not have:
        raise KeyError(f"target {target!r} is absent from all provided library tables")
    n_genes = len(have[0].sd)
    zacc = np.zeros(n_genes, dtype=np.float64)
    k = np.zeros(n_genes, dtype=np.float64)

    for L in have:
        sd = np.asarray(L.sd, dtype=np.float64)
        if exact_frozen:
            ok = L.avail & (sd > 0)
            if warn_small_sd:
                tiny_pos = ok & (sd < sd_floor)
                n_tiny = int(tiny_pos.sum())
                if n_tiny > 0:
                    warnings.warn(
                        f"evidence_weights[{L.name}]: {n_tiny} measured gene(s) have 0 < sd < {sd_floor:g}; "
                        f"leaving sd unchanged for frozen parity (pass exact_frozen=False to floor).",
                        RuntimeWarning,
                        stacklevel=2,
                    )
            sd_eff = np.where(ok, sd, 1.0)
        else:
            near_zero = L.avail & (sd < sd_floor)
            n_bad = int(near_zero.sum())
            if n_bad > 0:
                warnings.warn(
                    f"evidence_weights[{L.name}]: {n_bad} measured gene(s) have sd < {sd_floor:g}; "
                    f"applying sd_floor={sd_floor:g} for numerical stability.",
                    RuntimeWarning,
                    stacklevel=2,
                )
            ok = L.avail & (np.maximum(sd, sd_floor) > 0)
            sd_eff = np.where(ok, np.maximum(sd, sd_floor), 1.0)
        zacc += np.where(ok, L.row[L.idx[target]].astype(np.float64) / sd_eff, 0.0)
        k += ok

    z = np.divide(zacc, np.sqrt(k), out=np.zeros_like(zacc), where=k > 0)
    z2 = z * z
    return w0 + (1.0 - w0) * (z2 / (z2 + float(kappa))) * (k / (k + 1.0))


def shrink_rms(row: np.ndarray, w: np.ndarray) -> np.ndarray:
    """RMS-preserving shrinkage `shrink(row, w)` (stage_b_eval.py:102-104)."""
    r = np.asarray(row, dtype=np.float64)
    ww = np.asarray(w, dtype=np.float64)
    rin = float(np.sqrt(np.mean(r * r)))
    new = r * ww
    rout = float(np.sqrt(np.mean(new * new)))
    return new * (rin / rout) if (rin > 0.0 and rout > 0.0) else new


def gene_mask(
    dest_avail: np.ndarray,
    dest_basal_cpm: np.ndarray,
    sources: Sequence[SourceTable],
    target: str,
    gene_to_idx: Mapping[str, int],
    g_cpm: float = G_CPM,
    own_alias: Mapping[str, str] | None = None,
) -> np.ndarray:
    """Evaluation gene mask G(c, t): target cell type measured & control CPM >= 5 & >= 1 reference screen & knocked-down gene excluded."""
    have = [s for s in sources if target in s.idx]
    union = np.zeros_like(dest_avail, dtype=bool)
    for s in have:
        union |= s.avail
    g = np.asarray(dest_avail, dtype=bool) & (np.asarray(dest_basal_cpm, dtype=np.float64) >= g_cpm) & union
    j = gene_to_idx.get(target)
    if j is None and own_alias and target in own_alias:
        j = gene_to_idx.get(own_alias[target])
    if j is not None:
        g[j] = False
    return g
