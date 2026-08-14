from __future__ import annotations

from pathlib import Path
import argparse
import json
import zipfile
import warnings

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

FEATURES = [
    "voltage_V", "current_A", "power_W", "frequency_Hz", "power_factor",
    "PE_m3", "PE_m4", "PE_m5", "WPE", "MSPE", "CV", "delta_PF", "SII",
]
IDX = {f: i for i, f in enumerate(FEATURES)}
FILES = {
    "S1": "station1_normal_features.csv",
    "S2": "station2_medium_features.csv",
    "S3": "station3_high_features.csv",
}

# Frozen DT-RLR / MA-DT-RLR semantics inherited from Papers 2-3.
BLOCK = 3600
ETA = 0.20
FAST_Z = 4.0
PERSIST = 3
EPS = 1e-12

# Benign operating-regime transitions: same engineering perturbation families as Paper 3,
# but with a finite transition followed by a persistent plateau.
BENIGN_REGIMES = {
    "VOLTAGE_REGIME": ("mult", ["voltage_V"], 0.10),
    "LOAD_REGIME": ("mult", ["current_A", "power_W"], 0.20),
    "SENSOR_GAIN_REGIME": ("mult", ["voltage_V", "current_A", "power_W"], 0.10),
    "FREQUENCY_REGIME": ("add", ["frequency_Hz"], 0.50),
}


def block_stats(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    arr = np.asarray(arr, dtype=float)
    c = np.nanmedian(arr, axis=0)
    q1 = np.nanquantile(arr, 0.25, axis=0)
    q3 = np.nanquantile(arr, 0.75, axis=0)
    s = q3 - q1
    mad = 1.4826 * np.nanmedian(np.abs(arr - c), axis=0)
    sd = np.nanstd(arr, axis=0)
    s = np.where(np.isfinite(s) & (s > EPS), s, mad)
    s = np.where(np.isfinite(s) & (s > EPS), s, sd)
    s = np.where(np.isfinite(s) & (s > EPS), s, 1.0)
    return c, s


def trigger_thresholds(ref_x: np.ndarray):
    c, s = block_stats(ref_x)
    ds = []
    for start in range(0, len(ref_x), BLOCK):
        xb = ref_x[start : min(start + BLOCK, len(ref_x))]
        if len(xb) < 100:
            continue
        fc, _ = block_stats(xb)
        d = float(np.nanmax(np.abs((fc - c) / s)))
        if np.isfinite(d):
            ds.append(d)
    ds = np.asarray(ds, dtype=float)
    gon = max(float(np.quantile(ds, 0.95)), 0.50)
    goff = max(float(np.quantile(ds, 0.75)), 0.70 * gon)
    if goff >= gon:
        goff = 0.85 * gon
    return c, s, gon, goff, ds


def robust_evidence(xb: np.ndarray, c: np.ndarray, s: np.ndarray) -> float:
    z = np.nanmax(np.abs((xb - c) / s), axis=1)
    z = z[np.isfinite(z)]
    return float(np.nanmedian(z)) if len(z) else np.nan


def normalized_reference_shift(c_from, s_from, c_to) -> float:
    return float(np.nanmax(np.abs((c_to - c_from) / s_from)))


def apply_persistent_regime(
    x: np.ndarray,
    scenario: str,
    start_sample: int,
    transition_samples: int,
) -> np.ndarray:
    kind, names, amp = BENIGN_REGIMES[scenario]
    y = np.array(x, dtype=float, copy=True)
    n = len(y)
    if start_sample >= n:
        return y
    transition_samples = max(1, int(transition_samples))
    ramp_end = min(n, start_sample + transition_samples)
    profile = np.zeros(n, dtype=float)
    if ramp_end > start_sample:
        profile[start_sample:ramp_end] = np.linspace(0.0, 1.0, ramp_end - start_sample, endpoint=True)
    if ramp_end < n:
        profile[ramp_end:] = 1.0
    for f in names:
        j = IDX[f]
        if kind == "mult":
            y[:, j] = x[:, j] * (1.0 + amp * profile)
        else:
            y[:, j] = x[:, j] + amp * profile
    return y


def first_clean_window(anomaly: np.ndarray, n_samples: int, min_start: int = 0) -> int | None:
    """Find a contiguous base window with no labelled anomaly rows."""
    anomaly = np.asarray(anomaly, dtype=int)
    if n_samples <= 0 or n_samples > len(anomaly):
        return None
    # blockwise candidate starts keep the stress aligned with the DT-RLR block semantics.
    for start in range((min_start // BLOCK) * BLOCK, len(anomaly) - n_samples + 1, BLOCK):
        if start < min_start:
            continue
        if int(anomaly[start : start + n_samples].sum()) == 0:
            return start
    return None


def measured_incipient_residuals(ev: pd.DataFrame, pre_samples: int = 900):
    """
    Exploratory Paper-4 stress library.

    Each measured incipient event is represented as its feature residual relative to a robust
    local pre-event baseline. This is intentionally marked exploratory: before publication it
    must be reconciled against the exact Paper-3 persistent-stress constructor.
    """
    out = []
    inc = ev[(ev["anomaly"].eq(1)) & (ev["severity"].astype(str).str.lower().eq("incipient"))]
    for event_id, g in inc.groupby("event_id", sort=False):
        idx = g.index.to_numpy()
        if len(idx) == 0:
            continue
        i0, i1 = int(idx.min()), int(idx.max()) + 1
        p0 = max(0, i0 - pre_samples)
        pre = ev.loc[p0 : i0 - 1, FEATURES].to_numpy(float) if i0 > p0 else np.empty((0, len(FEATURES)))
        if len(pre) < 100:
            continue
        base_c, _ = block_stats(pre)
        event_x = ev.loc[i0 : i1 - 1, FEATURES].to_numpy(float)
        residual = event_x - base_c
        residual = residual[np.isfinite(residual).any(axis=1)]
        if len(residual) < 5:
            continue
        out.append((str(event_id), residual))
    return out


def apply_cyclic_residual(base_x: np.ndarray, residual: np.ndarray) -> np.ndarray:
    rep = int(np.ceil(len(base_x) / len(residual)))
    r = np.tile(residual, (rep, 1))[: len(base_x)]
    # Preserve NaNs from the base stream; add only where both components are finite.
    y = np.array(base_x, dtype=float, copy=True)
    mask = np.isfinite(y) & np.isfinite(r)
    y[mask] = y[mask] + r[mask]
    return y


def load_station(zip_path: Path, station: str) -> pd.DataFrame:
    cols = FEATURES + ["segment_id", "anomaly", "anomaly_type", "severity", "event_id", "timestamp"]
    member = "controlled-fault-benchmark-v1.0/" + FILES[station]
    with zipfile.ZipFile(zip_path) as z:
        with z.open(member) as f:
            return pd.read_csv(f, usecols=lambda c: c in cols)


def read_guards(path: Path) -> dict[str, float]:
    g = pd.read_csv(path)
    return {str(r.target_station): float(r.q95) for r in g.itertuples(index=False)}


def log_stream(
    station: str,
    scenario_id: str,
    scenario_type: str,
    semantic_label: str,
    x: np.ndarray,
    anomaly: np.ndarray,
    c0: np.ndarray,
    s0: np.ndarray,
    gamma_on: float,
    gamma_off: float,
    c_guard: float,
    episode_start_sample: int,
    episode_end_sample: int | None,
    meta: dict,
) -> pd.DataFrame:
    """
    Run frozen MA-DT-RLR causal logic and add observational shadow logging.

    IMPORTANT: the shadow path never changes the official slow reference. It is an observer
    used only for Paper-4 Step-0 feature discovery.
    """
    c = np.array(c0, copy=True)
    s = np.array(s0, copy=True)

    active = False
    on_count = 0
    off_count = 0

    # Shadow observer starts at the first quarantined candidate and evolves independently.
    q_c = None
    q_s = None
    q_age = 0

    rows = []
    for bi, start in enumerate(range(0, len(x), BLOCK), start=1):
        end = min(start + BLOCK, len(x))
        xb = x[start:end]
        if len(xb) < 100:
            continue
        an_b = anomaly[start:end]

        # Current-state diagnostics are causal: before any update from this block.
        s_current = robust_evidence(xb, c, s)
        fc, fs = block_stats(xb)
        d_b = float(np.nanmax(np.abs((fc - c) / s)))

        turned_on = False
        turned_off = False
        if not active:
            on_count = on_count + 1 if d_b > gamma_on else 0
            if on_count >= PERSIST:
                active = True
                turned_on = True
                on_count = 0
                off_count = 0

        eligible_fraction = 0.0
        candidate_exists = False
        candidate_c = None
        candidate_s = None
        s_candidate = np.nan
        compression = np.nan
        quarantined = False
        committed = False
        candidate_shift = np.nan

        if active:
            fast_score = np.nanmax(np.abs((xb - fc) / fs), axis=1)
            keep = np.isfinite(fast_score) & (fast_score <= FAST_Z)
            eligible_fraction = float(np.mean(keep))
            if int(keep.sum()) >= 100:
                bc, bs = block_stats(xb[keep])
                candidate_c = (1.0 - ETA) * c + ETA * bc
                candidate_s = (1.0 - ETA) * s + ETA * bs
                candidate_exists = True
                s_candidate = robust_evidence(xb, candidate_c, candidate_s)
                if np.isfinite(s_current) and s_current > EPS and np.isfinite(s_candidate):
                    compression = 100.0 * (1.0 - s_candidate / s_current)
                candidate_shift = normalized_reference_shift(c, s, candidate_c)

                quarantined = bool(np.isfinite(compression) and compression > c_guard)
                if quarantined:
                    # Initialize/re-anchor the observational shadow only when there is a new
                    # unsafe proposal. It is not used by the official MA-DT-RLR path.
                    if q_c is None:
                        q_c = np.array(candidate_c, copy=True)
                        q_s = np.array(candidate_s, copy=True)
                        q_age = 0
                else:
                    c = candidate_c
                    s = candidate_s
                    committed = True

        # Shadow observation of the current block.
        shadow_evidence = np.nan
        shadow_gap = np.nan
        shadow_compat = np.nan
        shadow_shift = np.nan
        if q_c is not None:
            q_age += 1
            shadow_evidence = robust_evidence(xb, q_c, q_s)
            shadow_gap = s_current - shadow_evidence if np.isfinite(s_current) and np.isfinite(shadow_evidence) else np.nan
            shadow_compat = shadow_evidence
            shadow_shift = normalized_reference_shift(c, s, q_c)

            # Evolve shadow counterfactually with the same fast-context gate, but never feed it
            # back into official diagnosis. This yields a trajectory feature, not a new method.
            q_fast_score = np.nanmax(np.abs((xb - fc) / fs), axis=1)
            q_keep = np.isfinite(q_fast_score) & (q_fast_score <= FAST_Z)
            if int(q_keep.sum()) >= 100:
                q_bc, q_bs = block_stats(xb[q_keep])
                q_c = (1.0 - ETA) * q_c + ETA * q_bc
                q_s = (1.0 - ETA) * q_s + ETA * q_bs

        if active:
            d_post = float(np.nanmax(np.abs((fc - c) / s)))
            off_count = off_count + 1 if d_post < gamma_off else 0
            if off_count >= PERSIST:
                active = False
                turned_off = True
                off_count = 0
                on_count = 0

        in_episode = start < (episode_end_sample if episode_end_sample is not None else len(x)) and end > episode_start_sample
        time_from_episode_min = (start - episode_start_sample) / 60.0

        rec = {
            "scenario_id": scenario_id,
            "station": station,
            "scenario_type": scenario_type,
            "semantic_label": semantic_label,
            "block": bi,
            "start_sample": start,
            "end_sample": end,
            "time_from_episode_min": time_from_episode_min,
            "in_episode": bool(in_episode),
            "anomaly_fraction": float(np.mean(an_b == 1)),
            "D_b": d_b,
            "gamma_on": gamma_on,
            "gamma_off": gamma_off,
            "adaptation_active": bool(active),
            "turned_on": turned_on,
            "turned_off": turned_off,
            "eligible_fraction": eligible_fraction,
            "candidate_exists": candidate_exists,
            "S_current": s_current,
            "S_candidate": s_candidate,
            "C_b": compression,
            "C_guard": c_guard,
            "candidate_reference_shift": candidate_shift,
            "quarantined": quarantined,
            "committed": committed,
            "shadow_age_blocks": q_age if q_c is not None else 0,
            "S_shadow": shadow_evidence,
            "current_shadow_gap": shadow_gap,
            "shadow_compatibility": shadow_compat,
            "shadow_reference_shift": shadow_shift,
        }
        rec.update(meta)
        rows.append(rec)

    return pd.DataFrame(rows)


def run_station(args, station: str, guards: dict[str, float]):
    df = load_station(args.data_zip, station)
    first_segment = sorted(df.segment_id.dropna().unique())[0]
    ref = df[df.segment_id.eq(first_segment)].reset_index(drop=True)
    ev = df[~df.segment_id.eq(first_segment)].reset_index(drop=True)

    ref_x = ref[FEATURES].to_numpy(float)
    c0, s0, gon, goff, dref = trigger_thresholds(ref_x)
    base_x = ev[FEATURES].to_numpy(float)
    anomaly = ev["anomaly"].fillna(0).to_numpy(int)

    start_sample = int(args.start_hour * BLOCK)
    transition_samples = int(args.transition_hour * BLOCK)
    benign_end = min(len(base_x), start_sample + int(args.followup_hour * BLOCK))

    outputs = []
    for name in BENIGN_REGIMES:
        x_regime = apply_persistent_regime(base_x, name, start_sample, transition_samples)
        meta = {
            "scenario_shape": "transition_then_plateau",
            "transition_hour": float(args.transition_hour),
            "followup_hour": float(args.followup_hour),
            "source_event_id": "",
            "stress_duration_min": np.nan,
            "exploratory_fault_constructor": False,
        }
        outputs.append(
            log_stream(
                station=station,
                scenario_id=f"{station}::{name}",
                scenario_type=name,
                semantic_label="BENIGN_REGIME",
                x=x_regime,
                anomaly=anomaly,
                c0=c0,
                s0=s0,
                gamma_on=gon,
                gamma_off=goff,
                c_guard=guards[station],
                episode_start_sample=start_sample,
                episode_end_sample=benign_end,
                meta=meta,
            )
        )

    # Optional exploratory persistent-fault stress. Kept separate so that exact Paper-3
    # construction can later replace it without changing the logger.
    if args.enable_fault_stress:
        duration_samples = int(args.fault_duration_min * 60)
        clean_start = first_clean_window(anomaly, duration_samples, min_start=start_sample)
        residuals = measured_incipient_residuals(ev)
        if clean_start is None:
            print(f"[{station}] no fully clean {args.fault_duration_min:.0f}-min base window found; fault stress skipped")
        elif not residuals:
            print(f"[{station}] no usable measured incipient residuals found; fault stress skipped")
        else:
            clean_end = clean_start + duration_samples
            for event_id, residual in residuals:
                x_fault = np.array(base_x, copy=True)
                x_fault[clean_start:clean_end] = apply_cyclic_residual(
                    base_x[clean_start:clean_end], residual
                )
                meta = {
                    "scenario_shape": "cyclic_measured_residual_exploratory",
                    "transition_hour": np.nan,
                    "followup_hour": float(args.fault_duration_min / 60.0),
                    "source_event_id": event_id,
                    "stress_duration_min": float(args.fault_duration_min),
                    "exploratory_fault_constructor": True,
                }
                outputs.append(
                    log_stream(
                        station=station,
                        scenario_id=f"{station}::PERSISTENT_FAULT::{event_id}",
                        scenario_type="PERSISTENT_INCIPIENT_FAULT",
                        semantic_label="PERSISTENT_FAULT",
                        x=x_fault,
                        anomaly=anomaly,
                        c0=c0,
                        s0=s0,
                        gamma_on=gon,
                        gamma_off=goff,
                        c_guard=guards[station],
                        episode_start_sample=clean_start,
                        episode_end_sample=clean_end,
                        meta=meta,
                    )
                )

    out = pd.concat(outputs, ignore_index=True)
    out["reference_D95"] = float(np.quantile(dref, 0.95))
    out["reference_Dmax"] = float(np.max(dref))
    return out


def episode_features(traj: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sid, g in traj[traj["in_episode"]].groupby("scenario_id", sort=False):
        q = g[g["quarantined"] | (g["shadow_age_blocks"] > 0)].copy()
        if len(q) == 0:
            use = g.copy()
        else:
            use = q

        def med(col):
            x = pd.to_numeric(use[col], errors="coerce").dropna().to_numpy(float)
            return float(np.median(x)) if len(x) else np.nan

        def iqr(col):
            x = pd.to_numeric(use[col], errors="coerce").dropna().to_numpy(float)
            return float(np.quantile(x, 0.75) - np.quantile(x, 0.25)) if len(x) else np.nan

        def slope(col):
            y = pd.to_numeric(use[col], errors="coerce").to_numpy(float)
            x = pd.to_numeric(use["time_from_episode_min"], errors="coerce").to_numpy(float)
            m = np.isfinite(x) & np.isfinite(y)
            if m.sum() < 2:
                return np.nan
            return float(np.polyfit(x[m], y[m], 1)[0])

        r0 = g.iloc[0]
        rows.append({
            "scenario_id": sid,
            "station": r0.station,
            "scenario_type": r0.scenario_type,
            "semantic_label": r0.semantic_label,
            "source_event_id": r0.source_event_id,
            "n_episode_blocks": int(len(g)),
            "n_quarantine_blocks": int(g.quarantined.sum()),
            "quarantine_fraction": float(g.quarantined.mean()),
            "max_shadow_age_blocks": int(g.shadow_age_blocks.max()),
            "median_C": med("C_b"),
            "iqr_C": iqr("C_b"),
            "slope_C_per_min": slope("C_b"),
            "median_gap": med("current_shadow_gap"),
            "iqr_gap": iqr("current_shadow_gap"),
            "slope_gap_per_min": slope("current_shadow_gap"),
            "median_shadow_compat": med("shadow_compatibility"),
            "iqr_shadow_compat": iqr("shadow_compatibility"),
            "median_candidate_shift": med("candidate_reference_shift"),
            "median_shadow_shift": med("shadow_reference_shift"),
            "median_D": med("D_b"),
            "median_anomaly_fraction": med("anomaly_fraction"),
            "exploratory_fault_constructor": bool(r0.exploratory_fault_constructor),
        })
    return pd.DataFrame(rows)


def parse_args():
    p = argparse.ArgumentParser(
        description="Paper 4 Step-0: quarantine/shadow trajectory logger on frozen MA-DT-RLR semantics."
    )
    p.add_argument("--data-zip", type=Path, default=Path("/mnt/data/ZENODO_UPLOAD_v1.0.zip"))
    p.add_argument(
        "--guard-csv",
        type=Path,
        default=Path("/mnt/data/paper4_step0_source/source_only_q95_guard_by_target.csv"),
    )
    p.add_argument("--outdir", type=Path, default=Path("/mnt/data/paper4_step0_results"))
    p.add_argument("--stations", nargs="+", default=["S1", "S2", "S3"], choices=["S1", "S2", "S3"])
    p.add_argument("--start-hour", type=float, default=24.0, help="Start of benign regime transition in deployment stream.")
    p.add_argument("--transition-hour", type=float, default=3.0, help="Duration of transition into the new benign regime.")
    p.add_argument("--followup-hour", type=float, default=12.0, help="Episode window used for Step-0 analysis.")
    p.add_argument("--enable-fault-stress", action="store_true", help="Also generate exploratory cyclic persistent-fault stress from measured incipient residuals.")
    p.add_argument("--fault-duration-min", type=float, default=360.0)
    return p.parse_args()


def main():
    args = parse_args()
    args.outdir.mkdir(parents=True, exist_ok=True)
    guards = read_guards(args.guard_csv)

    all_traj = []
    for st in args.stations:
        print(f"running {st} ...", flush=True)
        all_traj.append(run_station(args, st, guards))

    traj = pd.concat(all_traj, ignore_index=True)
    feats = episode_features(traj)

    traj_path = args.outdir / "step0_quarantine_trajectories.csv"
    feat_path = args.outdir / "step0_episode_features.csv"
    traj.to_csv(traj_path, index=False)
    feats.to_csv(feat_path, index=False)

    config = {
        "BLOCK": BLOCK,
        "ETA": ETA,
        "FAST_Z": FAST_Z,
        "PERSIST": PERSIST,
        "guard_source": str(args.guard_csv),
        "guards": guards,
        "start_hour": args.start_hour,
        "transition_hour": args.transition_hour,
        "followup_hour": args.followup_hour,
        "enable_fault_stress": bool(args.enable_fault_stress),
        "fault_duration_min": args.fault_duration_min,
        "note": (
            "Shadow state is observational only and never changes the official MA-DT-RLR slow reference. "
            "The optional persistent-fault constructor is exploratory and must be reconciled with the exact Paper-3 constructor before publication."
        ),
    }
    (args.outdir / "step0_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")

    print(f"saved: {traj_path}")
    print(f"saved: {feat_path}")
    print("\nEpisode summary:")
    print(feats.groupby(["semantic_label", "scenario_type"], dropna=False)[
        ["n_quarantine_blocks", "median_C", "median_gap", "median_shadow_compat"]
    ].mean(numeric_only=True).to_string())


if __name__ == "__main__":
    main()
