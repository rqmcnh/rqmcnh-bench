from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence
import warnings as pywarnings
import numpy as np

from rqmcnh_bench.models.base import SORKIN_MASKS

_LETTER_SET_TO_KEY: dict[frozenset[str], str] = {
    frozenset(): "0",
    frozenset({"A"}): "A",
    frozenset({"B"}): "B",
    frozenset({"C"}): "C",
    frozenset({"A", "B"}): "AB",
    frozenset({"B", "C"}): "BC",
    frozenset({"C", "A"}): "CA",
    frozenset({"A", "B", "C"}): "ABC",
}

_BINARY_TO_KEY: dict[str, str] = {
    "000": "0",
    "100": "A",
    "010": "B",
    "001": "C",
    "110": "AB",
    "011": "BC",
    "101": "CA",
    "111": "ABC",
}


@dataclass(frozen=True)
class NWBSessionSummary:
    file_path: str
    session_description: str
    n_units: int
    unit_ids: tuple[int, ...]
    n_trials: int
    trial_columns: tuple[str, ...]
    sample_column_values: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class StationarityQC:
    """Split-half and 4-quartile non-monotonic stationarity QC plus optional
    spike-sorting collision (shadowing) flags."""
    max_abs_z_drift: float
    max_quartile_z_drift: float
    worst_condition: str
    min_trials_per_condition: int
    collision_pairs_flagged: tuple[str, ...]
    warnings: tuple[str, ...]


def normalize_sorkin_mask(raw_label: Any) -> str | None:
    if raw_label is None:
        return None
    if isinstance(raw_label, (bytes, np.bytes_)):
        raw_label = raw_label.decode("utf-8", errors="ignore")

    s = str(raw_label).strip().upper()
    if s in {"", "0", "NONE", "NULL", "EMPTY", "BLANK", "BASELINE", "OFF"}:
        return "0"
    if s in _BINARY_TO_KEY:
        return _BINARY_TO_KEY[s]

    cleaned = s.replace("+", "").replace(",", "").replace("_", "").replace("-", "").replace(" ", "")
    if cleaned in _BINARY_TO_KEY:
        return _BINARY_TO_KEY[cleaned]
    if cleaned and set(cleaned).issubset({"A", "B", "C"}):
        return _LETTER_SET_TO_KEY[frozenset(cleaned)]
    return None


def normalize_kcbs_context(raw_label: Any, one_indexed: bool = False) -> int | None:
    if raw_label is None:
        return None
    if isinstance(raw_label, (bytes, np.bytes_)):
        raw_label = raw_label.decode("utf-8", errors="ignore")

    if isinstance(raw_label, (int, np.integer)):
        idx = int(raw_label) - (1 if one_indexed else 0)
        return idx if 0 <= idx <= 4 else None

    s = str(raw_label).strip().lower()
    for prefix in ("context_", "context-", "context", "ctx_", "ctx", "c_", "c"):
        if s.startswith(prefix) and s[len(prefix):].isdigit():
            idx = int(s[len(prefix):]) - (1 if one_indexed else 0)
            return idx if 0 <= idx <= 4 else None

    if s.isdigit():
        idx = int(s) - (1 if one_indexed else 0)
        return idx if 0 <= idx <= 4 else None
    return None


def count_spikes_in_windows(
    spike_times_s: np.ndarray,
    trial_starts_s: np.ndarray,
    window_start_ms: float = 1.0,
    window_end_ms: float = 15.0,
) -> np.ndarray:
    if window_end_ms <= window_start_ms:
        raise ValueError(f"window_end_ms ({window_end_ms}) must exceed window_start_ms ({window_start_ms}).")

    spikes = np.asarray(spike_times_s, dtype=float)
    if spikes.size > 1 and np.any(np.diff(spikes) < 0.0):
        spikes = np.sort(spikes)

    starts = np.asarray(trial_starts_s, dtype=float) + (window_start_ms * 1e-3)
    stops = np.asarray(trial_starts_s, dtype=float) + (window_end_ms * 1e-3)

    idx_lo = np.searchsorted(spikes, starts, side="left")
    idx_hi = np.searchsorted(spikes, stops, side="right")
    return (idx_hi - idx_lo).astype(int)


def first_spike_latencies_in_windows(
    spike_times_s: np.ndarray,
    trial_starts_s: np.ndarray,
    window_start_ms: float = 1.0,
    window_end_ms: float = 15.0,
) -> np.ndarray:
    spikes = np.asarray(spike_times_s, dtype=float)
    if spikes.size > 1 and np.any(np.diff(spikes) < 0.0):
        spikes = np.sort(spikes)

    t0 = np.asarray(trial_starts_s, dtype=float)
    starts = t0 + window_start_ms * 1e-3
    stops = t0 + window_end_ms * 1e-3

    idx_lo = np.searchsorted(spikes, starts, side="left")
    valid = idx_lo < spikes.size
    lat = np.full(t0.shape, np.inf, dtype=float)
    if np.any(valid):
        cand_t = spikes[idx_lo[valid]]
        in_win = cand_t <= stops[valid]
        hit_pos = np.flatnonzero(valid)[in_win]
        lat[hit_pos] = cand_t[in_win] - t0[hit_pos]
    return lat


def check_sorting_collisions(
    unit_spike_times: dict[int, np.ndarray],
    kcbs_unit_ids: Sequence[int],
    collision_half_win_ms: float = 1.5,
    flank_ms: tuple[float, float] = (5.0, 15.0),
    trough_ratio_warn: float = 0.5,
    unit_positions_um: dict[int, np.ndarray] | None = None,
    min_spacing_um: float = 120.0,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    flagged: list[str] = []
    warnings: list[str] = []

    if len(kcbs_unit_ids) != 5:
        return (), ()

    c_win = collision_half_win_ms * 1e-3
    f_lo, f_hi = flank_ms[0] * 1e-3, flank_ms[1] * 1e-3
    flank_width_ratio = (2.0 * (f_hi - f_lo)) / (2.0 * c_win)

    for k in range(5):
        u_a = kcbs_unit_ids[k]
        u_b = kcbs_unit_ids[(k + 1) % 5]
        pair_tag = f"({u_a},{u_b})"

        if unit_positions_um is not None and u_a in unit_positions_um and u_b in unit_positions_um:
            dist = float(np.linalg.norm(np.asarray(unit_positions_um[u_a]) - np.asarray(unit_positions_um[u_b])))
            if dist < min_spacing_um:
                flagged.append(pair_tag)
                warnings.append(
                    f"Electrode spacing warning for pair {pair_tag}: distance {dist:.1f} um < "
                    f"{min_spacing_um:.0f} um minimum (high Kilosort collision-shadowing risk)."
                )

        sa = np.sort(np.asarray(unit_spike_times[u_a], dtype=float))
        sb = np.sort(np.asarray(unit_spike_times[u_b], dtype=float))
        if sa.size < 50 or sb.size < 50:
            continue

        n_center = int(np.sum(np.searchsorted(sb, sa + c_win, side="right") - np.searchsorted(sb, sa - c_win, side="left")))
        n_pos = int(np.sum(np.searchsorted(sb, sa + f_hi, side="right") - np.searchsorted(sb, sa + f_lo, side="left")))
        n_neg = int(np.sum(np.searchsorted(sb, sa - f_lo, side="right") - np.searchsorted(sb, sa - f_hi, side="left")))
        expected_center = (n_pos + n_neg) / max(flank_width_ratio, 1e-9)

        if expected_center >= 10.0 and (n_center / expected_center) < trough_ratio_warn:
            if pair_tag not in flagged:
                flagged.append(pair_tag)
            warnings.append(
                f"Potential spike-sorting collision trough in pair {pair_tag}: zero-lag (+-{collision_half_win_ms} ms) "
                f"coincidences = {n_center} vs flank baseline {expected_center:.1f} "
                f"(ratio={n_center / expected_center:.2f} < {trough_ratio_warn:.2f})."
            )

    return tuple(flagged), tuple(warnings)


def run_stationarity_qc(
    grouped_values: dict[str, np.ndarray],
    min_recommended_trials: int = 200,
    z_drift_warn: float = 3.0,
    extra_flagged_pairs: tuple[str, ...] = (),
    extra_warnings: tuple[str, ...] = (),
) -> StationarityQC:
    warnings: list[str] = list(extra_warnings)
    max_half_z = 0.0
    max_q_z = 0.0
    worst = ""
    min_n = min((len(v) for v in grouped_values.values()), default=0)

    if min_n < min_recommended_trials:
        warnings.append(
            f"Low trial budget: minimum condition has {min_n} trials "
            f"(recommended >= {min_recommended_trials} for reliable bootstrap CIs)."
        )

    for key, arr in grouped_values.items():
        vals = np.asarray(arr, dtype=float)
        if vals.ndim == 2:
            vals = vals[:, 0] * vals[:, 1]
        n = len(vals)
        if n < 20:
            continue

        mid = n // 2
        h1, h2 = vals[:mid], vals[mid:]
        se = float(np.sqrt(np.var(h1, ddof=1) / len(h1) + np.var(h2, ddof=1) / len(h2)))
        z_half = abs(float(np.mean(h2) - np.mean(h1))) / se if se > 1e-12 else 0.0
        if z_half > max_half_z:
            max_half_z = z_half
            worst = str(key)

        if n >= 40:
            quartiles = np.array_split(vals, 4)
            q_means = [float(np.mean(q)) for q in quartiles]
            q_vars = [float(np.var(q, ddof=1) / len(q)) for q in quartiles]
            for i in range(4):
                for j in range(i + 1, 4):
                    se_q = float(np.sqrt(q_vars[i] + q_vars[j]))
                    zq = abs(q_means[j] - q_means[i]) / se_q if se_q > 1e-12 else 0.0
                    if zq > max_q_z:
                        max_q_z = zq
                        if zq > max_half_z:
                            worst = str(key)

    if max_half_z > z_drift_warn:
        warnings.append(
            f"Potential monotonic electrode drift in condition '{worst}' "
            f"(split-half |z| = {max_half_z:.2f} > {z_drift_warn:.1f})."
        )
    elif max_q_z > (z_drift_warn + 0.5):
        warnings.append(
            f"Potential non-monotonic (U-shaped/washout) drift in condition '{worst}' "
            f"(4-quartile max |z| = {max_q_z:.2f} > {z_drift_warn + 0.5:.1f})."
        )

    return StationarityQC(
        max_abs_z_drift=round(max_half_z, 4),
        max_quartile_z_drift=round(max_q_z, 4),
        worst_condition=worst,
        min_trials_per_condition=int(min_n),
        collision_pairs_flagged=extra_flagged_pairs,
        warnings=tuple(warnings),
    )


def extract_sorkin_counts_from_arrays(
    spike_times_s: np.ndarray,
    trial_starts_s: np.ndarray,
    raw_mask_labels: Sequence[Any],
    window_start_ms: float = 1.0,
    window_end_ms: float = 15.0,
) -> tuple[dict[str, np.ndarray], StationarityQC]:
    all_counts = count_spikes_in_windows(
        spike_times_s=spike_times_s,
        trial_starts_s=trial_starts_s,
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
    )

    buckets: dict[str, list[int]] = {k: [] for k in SORKIN_MASKS}
    for count, raw_lbl in zip(all_counts, raw_mask_labels):
        key = normalize_sorkin_mask(raw_lbl)
        if key is not None:
            buckets[key].append(int(count))

    missing = [k for k, vals in buckets.items() if len(vals) == 0]
    if missing:
        raise ValueError(f"Missing trials for Sorkin condition(s): {missing}")

    counts_dict = {k: np.asarray(v, dtype=int) for k, v in buckets.items()}
    qc = run_stationarity_qc(counts_dict, min_recommended_trials=300)
    return counts_dict, qc


def extract_kcbs_outcomes_from_arrays(
    unit_spike_times: dict[int, np.ndarray],
    trial_starts_s: np.ndarray,
    raw_context_labels: Sequence[Any],
    kcbs_unit_ids: Sequence[int],
    window_start_ms: float = 1.0,
    window_end_ms: float = 15.0,
    spike_threshold: int = 1,
    one_indexed_contexts: bool = False,
    mode: str = "first_spike_race",
    dual_window_ms: tuple[float, float, float, float] | None = None,
    unit_positions_um: dict[int, np.ndarray] | None = None,
) -> tuple[dict[int, np.ndarray], StationarityQC]:
    starts_arr = np.asarray(trial_starts_s, dtype=float)
    ctx_indices: dict[int, list[int]] = {k: [] for k in range(5)}
    for idx, raw_lbl in enumerate(raw_context_labels):
        k = normalize_kcbs_context(raw_lbl, one_indexed=one_indexed_contexts)
        if k is not None:
            ctx_indices[k].append(idx)

    missing = [k for k, idxs in ctx_indices.items() if len(idxs) == 0]
    if missing:
        raise ValueError(f"Missing trials for KCBS context(s): {missing}")

    outcomes: dict[int, np.ndarray] = {}
    flagged_pairs: tuple[str, ...] = ()
    extra_warns: list[str] = []

    if dual_window_ms is not None:
        if len(kcbs_unit_ids) != 1:
            raise ValueError("dual_window_ms mode expects exactly 1 unit ID.")
        warn_msg = (
            "dual_window_ms probes sequential temporal epochs on a single unit (Leggett-Garg / refractory regime), "
            "NOT simultaneous spatial-mode KCBS compatibility."
        )
        pywarnings.warn(warn_msg, UserWarning, stacklevel=2)
        extra_warns.append(warn_msg)
        u_spikes = unit_spike_times[kcbs_unit_ids[0]]
        t1a, t2a, t1b, t2b = dual_window_ms
        for k in range(5):
            t0 = starts_arr[ctx_indices[k]]
            c1 = count_spikes_in_windows(u_spikes, t0, t1a, t2a)
            c2 = count_spikes_in_windows(u_spikes, t0, t1b, t2b)
            r1 = np.where(c1 >= spike_threshold, 1, -1)
            r2 = np.where(c2 >= spike_threshold, 1, -1)
            outcomes[k] = np.column_stack([r1, r2])
    else:
        if len(kcbs_unit_ids) != 5:
            raise ValueError(f"5-unit cyclic mode requires exactly 5 unit IDs, got {len(kcbs_unit_ids)}.")

        flagged_pairs, col_warns = check_sorting_collisions(
            unit_spike_times=unit_spike_times,
            kcbs_unit_ids=kcbs_unit_ids,
            unit_positions_um=unit_positions_um,
        )
        extra_warns.extend(col_warns)

        for k in range(5):
            t0 = starts_arr[ctx_indices[k]]
            if mode == "first_spike_race":
                lats = np.column_stack(
                    [
                        first_spike_latencies_in_windows(
                            unit_spike_times[uid], t0, window_start_ms, window_end_ms
                        )
                        for uid in kcbs_unit_ids
                    ]
                )
                min_lat = np.min(lats, axis=1)
                fired = np.isfinite(min_lat)
                winner = np.argmin(lats, axis=1)
                r1 = np.where(fired & (winner == k), 1, -1)
                r2 = np.where(fired & (winner == ((k + 1) % 5)), 1, -1)
                outcomes[k] = np.column_stack([r1, r2])
            elif mode == "window_threshold":
                u_a = kcbs_unit_ids[k]
                u_b = kcbs_unit_ids[(k + 1) % 5]
                c1 = count_spikes_in_windows(unit_spike_times[u_a], t0, window_start_ms, window_end_ms)
                c2 = count_spikes_in_windows(unit_spike_times[u_b], t0, window_start_ms, window_end_ms)
                r1 = np.where(c1 >= spike_threshold, 1, -1)
                r2 = np.where(c2 >= spike_threshold, 1, -1)
                outcomes[k] = np.column_stack([r1, r2])
            else:
                raise ValueError(f"Unknown KCBS extraction mode: {mode}")

    qc = run_stationarity_qc(
        {f"ctx_{k}": v for k, v in outcomes.items()},
        min_recommended_trials=200,
        extra_flagged_pairs=flagged_pairs,
        extra_warnings=tuple(extra_warns),
    )
    return outcomes, qc
# =============================================================================
# NWB 2.x FILE I/O LAYER (PYNWB PRIMARY + DIRECT H5PY FALLBACK)
# =============================================================================

def _try_import_pynwb() -> Any | None:
    try:
        import pynwb
        return pynwb
    except ImportError:
        return None


def _decode_str(val: Any) -> str:
    if isinstance(val, (bytes, np.bytes_)):
        return val.decode("utf-8", errors="ignore")
    return str(val)


def _read_nwb_h5py_raw(nwb_path: str | Path) -> dict[str, Any]:
    """Read standard NWB 2.x HDF5 /units, /intervals/trials, and electrode coordinates
    directly via h5py so NWB ingestion works even in minimal environments without pynwb."""
    import h5py

    out: dict[str, Any] = {
        "session_description": "",
        "unit_ids": [],
        "unit_spikes": {},
        "unit_positions_um": {},
        "trial_starts": np.array([], dtype=float),
        "trial_columns": {},
    }
    with h5py.File(str(nwb_path), "r") as f:
        if "session_description" in f:
            out["session_description"] = _decode_str(f["session_description"][()])

        # --- Units table ---
        if "units" in f:
            ug = f["units"]
            if "id" in ug:
                uids = [int(x) for x in ug["id"][:]]
            elif "spike_times_index" in ug:
                uids = list(range(len(ug["spike_times_index"])))
            else:
                uids = []
            out["unit_ids"] = uids

            if "spike_times" in ug and "spike_times_index" in ug:
                flat = np.asarray(ug["spike_times"][:], dtype=float)
                idx = np.asarray(ug["spike_times_index"][:], dtype=int)
                prev = 0
                for uid, end in zip(uids, idx):
                    out["unit_spikes"][uid] = flat[prev:int(end)]
                    prev = int(end)

            # Extract 3D/2D electrode positions if available via peak_channel_id / electrodes
            elec_pos_by_row: dict[int, np.ndarray] = {}
            elec_pos_by_id: dict[int, np.ndarray] = {}
            elec_group = f.get("general/extracellular_ephys/electrodes")
            if elec_group is not None:
                coord_keys = [k for k in ("x", "y", "z", "rel_x", "rel_y", "rel_z") if k in elec_group]
                use_keys = [k for k in ("x", "y", "z") if k in elec_group]
                if len(use_keys) < 2:
                    use_keys = [k for k in ("rel_x", "rel_y", "rel_z") if k in elec_group]
                if len(use_keys) >= 2:
                    cols = [np.asarray(elec_group[k][:], dtype=float) for k in use_keys]
                    coords = np.column_stack(cols)
                    e_ids = [int(x) for x in elec_group["id"][:]] if "id" in elec_group else list(range(len(coords)))
                    for row_i, (eid, pt) in enumerate(zip(e_ids, coords)):
                        if np.all(np.isfinite(pt)):
                            elec_pos_by_row[row_i] = pt
                            elec_pos_by_id[eid] = pt

            if elec_pos_by_row:
                if "electrodes" in ug and "electrodes_index" in ug:
                    e_flat = np.asarray(ug["electrodes"][:], dtype=int)
                    e_idx = np.asarray(ug["electrodes_index"][:], dtype=int)
                    prev = 0
                    for uid, end in zip(uids, e_idx):
                        rows_u = e_flat[prev:int(end)]
                        prev = int(end)
                        if len(rows_u) > 0 and int(rows_u[0]) in elec_pos_by_row:
                            out["unit_positions_um"][uid] = elec_pos_by_row[int(rows_u[0])]
                elif "peak_channel_id" in ug:
                    for uid, ch_id in zip(uids, ug["peak_channel_id"][:]):
                        if int(ch_id) in elec_pos_by_id:
                            out["unit_positions_um"][uid] = elec_pos_by_id[int(ch_id)]
                elif "max_electrode" in ug:
                    for uid, e_row in zip(uids, ug["max_electrode"][:]):
                        if int(e_row) in elec_pos_by_row:
                            out["unit_positions_um"][uid] = elec_pos_by_row[int(e_row)]

        # --- Trials table ---
        tg = f.get("intervals/trials")
        if tg is not None and "start_time" in tg:
            out["trial_starts"] = np.asarray(tg["start_time"][:], dtype=float)
            for k in tg.keys():
                ds = tg[k]
                if hasattr(ds, "shape") and len(ds.shape) == 1 and ds.shape[0] == len(out["trial_starts"]):
                    out["trial_columns"][k] = [_decode_str(v) for v in ds[:]]

    return out


def inspect_nwb(nwb_path: str | Path) -> NWBSessionSummary:
    """Inspect units, trial columns, and sample condition labels in an NWB 2.x file."""
    pynwb = _try_import_pynwb()
    path = Path(nwb_path)
    if pynwb is not None:
        with pynwb.NWBHDF5IO(str(path), mode="r", load_namespaces=True) as io:
            nwb = io.read()
            unit_ids = tuple(int(u) for u in nwb.units.id[:]) if nwb.units is not None else ()
            if nwb.trials is not None:
                n_trials = len(nwb.trials)
                cols = tuple(nwb.trials.colnames)
                samples: dict[str, tuple[str, ...]] = {}
                for col in cols:
                    if col in {"start_time", "stop_time"}:
                        continue
                    vals = nwb.trials[col][:]
                    uniq = sorted({str(v) for v in vals[: min(len(vals), 5000)]})
                    samples[col] = tuple(uniq[:12])
            else:
                n_trials, cols, samples = 0, (), {}
            return NWBSessionSummary(
                file_path=str(path),
                session_description=str(getattr(nwb, "session_description", "")),
                n_units=len(unit_ids),
                unit_ids=unit_ids,
                n_trials=n_trials,
                trial_columns=cols,
                sample_column_values=samples,
            )

    raw = _read_nwb_h5py_raw(path)
    cols = tuple(raw["trial_columns"].keys())
    samples = {
        c: tuple(sorted(set(raw["trial_columns"][c][:5000]))[:12])
        for c in cols
        if c not in {"start_time", "stop_time", "id"}
    }
    return NWBSessionSummary(
        file_path=str(path),
        session_description=raw["session_description"],
        n_units=len(raw["unit_ids"]),
        unit_ids=tuple(raw["unit_ids"]),
        n_trials=len(raw["trial_starts"]),
        trial_columns=cols,
        sample_column_values=samples,
    )


def load_sorkin_from_nwb(
    nwb_path: str | Path,
    unit_id: int,
    mask_column: str = "sorkin_mask",
    window_start_ms: float = 1.0,
    window_end_ms: float = 15.0,
) -> tuple[dict[str, np.ndarray], StationarityQC]:
    """Load 8-condition Sorkin spike counts for a single unit from an NWB 2.x file."""
    raw = _read_nwb_h5py_raw(nwb_path)
    if unit_id not in raw["unit_spikes"]:
        raise KeyError(f"Unit ID {unit_id} not found in NWB units table. Available: {raw['unit_ids'][:20]}")
    if mask_column not in raw["trial_columns"]:
        raise KeyError(f"Trials column '{mask_column}' not found. Available: {list(raw['trial_columns'].keys())}")

    return extract_sorkin_counts_from_arrays(
        spike_times_s=raw["unit_spikes"][unit_id],
        trial_starts_s=raw["trial_starts"],
        raw_mask_labels=raw["trial_columns"][mask_column],
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
    )


def load_kcbs_from_nwb(
    nwb_path: str | Path,
    kcbs_unit_ids: Sequence[int],
    context_column: str = "kcbs_context",
    window_start_ms: float = 1.0,
    window_end_ms: float = 15.0,
    spike_threshold: int = 1,
    one_indexed_contexts: bool = False,
    mode: str = "first_spike_race",
    dual_window_ms: tuple[float, float, float, float] | None = None,
) -> tuple[dict[int, np.ndarray], StationarityQC]:
    """Load 5-context CbD-KCBS paired binary outcomes from an NWB 2.x file."""
    raw = _read_nwb_h5py_raw(nwb_path)
    if context_column not in raw["trial_columns"]:
        raise KeyError(f"Trials column '{context_column}' not found. Available: {list(raw['trial_columns'].keys())}")

    unit_spikes: dict[int, np.ndarray] = {}
    for uid in set(kcbs_unit_ids):
        if uid not in raw["unit_spikes"]:
            raise KeyError(f"Unit ID {uid} not found in NWB units table.")
        unit_spikes[uid] = raw["unit_spikes"][uid]

    return extract_kcbs_outcomes_from_arrays(
        unit_spike_times=unit_spikes,
        trial_starts_s=raw["trial_starts"],
        raw_context_labels=raw["trial_columns"][context_column],
        kcbs_unit_ids=kcbs_unit_ids,
        window_start_ms=window_start_ms,
        window_end_ms=window_end_ms,
        spike_threshold=spike_threshold,
        one_indexed_contexts=one_indexed_contexts,
        mode=mode,
        dual_window_ms=dual_window_ms,
        unit_positions_um=raw["unit_positions_um"] or None,
    )
