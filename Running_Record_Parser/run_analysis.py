from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# ============================================================
# CONFIG
# ============================================================

DATA_DIR = Path(r"./run_data")          # folder with your CSV files
OUTPUT_DIR = Path(r"./run_output")      # analysis outputs

SHOW_PLOTS = True
SAVE_PLOTS = True

# Signal processing / detection
ACTIVE_STD_WINDOW_SEC = 0.75
ACTIVE_SMOOTH_SEC = 0.25
ACTIVE_THRESHOLD_FACTOR = 0.30
MIN_ACTIVE_DURATION_SEC = 8.0
ACTIVE_PADDING_SEC = 1.0

MIN_STEP_DISTANCE_SEC = 0.22
STEP_PROMINENCE_FACTOR = 0.30
STEP_SMOOTH_SEC = 0.08

START_FRACTION = 0.20
END_FRACTION = 0.20

GPS_MIN_MOVING_SPEED_MPS = 1.5  # below this is probably not running
MAX_REASONABLE_SPEED_MPS = 8.5  # sanity cap

# ============================================================
# FILES
# ============================================================

FILE_NAMES = {
    "accelerometer": "Accelerometer.csv",
    "accelerometer_uncalibrated": "AccelerometerUncalibrated.csv",
    "annotation": "Annotation.csv",
    "gravity": "Gravity.csv",
    "gyroscope": "Gyroscope.csv",
    "gyroscope_uncalibrated": "GyroscopeUncalibrated.csv",
    "location": "Location.csv",
    "metadata": "Metadata.csv",
    "orientation": "Orientation.csv",
    "total_acceleration": "TotalAcceleration.csv",
}


# ============================================================
# BASIC UTILS
# ============================================================

def ensure_output_dir() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def print_line() -> None:
    print("=" * 80)


def safe_read_csv(path: Path) -> Optional[pd.DataFrame]:
    if not path.exists():
        print(f"[WARN] Missing file: {path.name}")
        return None

    encodings = ["utf-8", "utf-8-sig", "latin1"]
    last_error = None

    for enc in encodings:
        try:
            df = pd.read_csv(path, encoding=enc)
            print(f"[INFO] Loaded {path.name} with encoding {enc}")
            return df
        except Exception as e:
            last_error = e

    print(f"[ERROR] Failed reading {path.name}: {last_error}")
    return None


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    mapping = {}
    for col in df.columns:
        c = str(col).strip().lower()
        c = c.replace(" ", "_").replace("-", "_").replace("/", "_")
        c = c.replace("(", "").replace(")", "").replace(".", "_")
        mapping[col] = c
    return df.rename(columns=mapping)


def find_time_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        "time",
        "timestamp",
        "timestamps",
        "seconds_elapsed",
        "elapsed_time",
        "relative_time",
        "time_s",
    ]
    for c in candidates:
        if c in df.columns:
            return c

    for c in df.columns:
        if "time" in c:
            return c
    return None


def parse_time_series(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    time_col = find_time_column(df)
    if time_col is None:
        raise ValueError("No time column found.")

    raw = df[time_col]
    numeric = pd.to_numeric(raw, errors="coerce")

    if numeric.notna().sum() > 0.8 * len(df):
        vals = numeric.astype(float)

        if time_col == "seconds_elapsed":
            time_s = vals - vals.iloc[0]
        else:
            median_val = float(np.nanmedian(vals))
            if median_val > 1e15:
                time_s = (vals - vals.iloc[0]) / 1e9
            elif median_val > 1e12:
                diffs = np.diff(vals.dropna())
                if len(diffs) and np.nanmedian(diffs) > 1e4:
                    time_s = (vals - vals.iloc[0]) / 1e6
                else:
                    time_s = (vals - vals.iloc[0]) / 1e3
            elif median_val > 1e9:
                diffs = np.diff(vals.dropna())
                if len(diffs) and np.nanmedian(diffs) > 10:
                    time_s = (vals - vals.iloc[0]) / 1e3
                else:
                    time_s = vals - vals.iloc[0]
            else:
                time_s = vals - vals.iloc[0]
    else:
        dt = pd.to_datetime(raw, errors="coerce")
        if dt.notna().sum() < 0.8 * len(df):
            raise ValueError(f"Could not parse time column {time_col}")
        time_s = (dt - dt.iloc[0]).dt.total_seconds()

    df["time_s"] = pd.to_numeric(time_s, errors="coerce")
    df = df.dropna(subset=["time_s"]).sort_values("time_s").reset_index(drop=True)
    return df


def estimate_sampling_rate(time_s: pd.Series) -> float:
    diffs = np.diff(time_s.values)
    diffs = diffs[np.isfinite(diffs)]
    diffs = diffs[diffs > 0]
    if len(diffs) == 0:
        return float("nan")
    return float(1.0 / np.median(diffs))


def moving_average(signal: np.ndarray, window_size: int) -> np.ndarray:
    if window_size <= 1:
        return signal.copy()
    kernel = np.ones(window_size) / window_size
    return np.convolve(signal, kernel, mode="same")


def moving_std(signal: np.ndarray, window_size: int) -> np.ndarray:
    if window_size <= 2:
        return np.zeros_like(signal)
    series = pd.Series(signal)
    return series.rolling(window=window_size, center=True, min_periods=1).std().fillna(0).values


def moving_median(signal: np.ndarray, window_size: int) -> np.ndarray:
    if window_size <= 2:
        return signal.copy()
    series = pd.Series(signal)
    return series.rolling(window=window_size, center=True, min_periods=1).median().bfill().ffill().values


def percent_change(old: float, new: float) -> float:
    if not np.isfinite(old) or old == 0:
        return np.nan
    return float((new - old) / abs(old) * 100.0)


def segment_indices(n: int, start_fraction: float, end_fraction: float) -> Tuple[slice, slice]:
    start_n = max(1, int(n * start_fraction))
    end_n = max(1, int(n * end_fraction))
    return slice(0, start_n), slice(n - end_n, n)


def normalize_score(value: float, good: float, bad: float) -> float:
    if not np.isfinite(value):
        return 50.0
    if good == bad:
        return 50.0
    if value <= good:
        return 100.0
    if value >= bad:
        return 0.0
    return float(100.0 * (bad - value) / (bad - good))


def score_label(score: float) -> str:
    if score >= 85:
        return "Excellent"
    if score >= 70:
        return "Good"
    if score >= 55:
        return "Fair"
    return "Needs work"


def save_or_show_plot(filename: str) -> None:
    if SAVE_PLOTS:
        plt.savefig(OUTPUT_DIR / filename, dpi=160, bbox_inches="tight")
    if SHOW_PLOTS:
        plt.show()
    else:
        plt.close()


def print_metric(name: str, value: object, unit: str = "") -> None:
    label = f"{name}:"
    if isinstance(value, (float, int, np.floating, np.integer)):
        if np.isfinite(value):
            print(f"{label:<36} {float(value):>12.3f} {unit}")
        else:
            print(f"{label:<36} {'N/A':>12}")
    else:
        print(f"{label:<36} {value}")


# ============================================================
# SENSOR COLUMN HELPERS
# ============================================================

def find_xyz_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str], Optional[str]]:
    common_sets = [
        ("x", "y", "z"),
        ("acceleration_x", "acceleration_y", "acceleration_z"),
        ("gyro_x", "gyro_y", "gyro_z"),
        ("rotation_x", "rotation_y", "rotation_z"),
    ]
    for x_col, y_col, z_col in common_sets:
        if all(c in df.columns for c in [x_col, y_col, z_col]):
            return x_col, y_col, z_col

    x_candidates = [c for c in df.columns if c == "x" or c.endswith("_x")]
    y_candidates = [c for c in df.columns if c == "y" or c.endswith("_y")]
    z_candidates = [c for c in df.columns if c == "z" or c.endswith("_z")]

    return (
        x_candidates[0] if x_candidates else None,
        y_candidates[0] if y_candidates else None,
        z_candidates[0] if z_candidates else None,
    )


def vector_magnitude(df: pd.DataFrame, x_col: str, y_col: str, z_col: str, out_col: str) -> pd.DataFrame:
    out = df.copy()
    x = pd.to_numeric(out[x_col], errors="coerce")
    y = pd.to_numeric(out[y_col], errors="coerce")
    z = pd.to_numeric(out[z_col], errors="coerce")
    out[out_col] = np.sqrt(x**2 + y**2 + z**2)
    return out


def prepare_motion_dataframe(df: Optional[pd.DataFrame], name: str) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None

    out = df.copy()
    x_col, y_col, z_col = find_xyz_columns(out)
    if x_col and y_col and z_col:
        out = vector_magnitude(out, x_col, y_col, z_col, f"{name}_mag")
        print(f"[INFO] {name}: using axes ({x_col}, {y_col}, {z_col})")
    return out


def choose_main_signal(df: pd.DataFrame, preferred_mag_col: str) -> np.ndarray:
    if preferred_mag_col in df.columns:
        return pd.to_numeric(df[preferred_mag_col], errors="coerce").interpolate().bfill().ffill().values

    x_col, y_col, z_col = find_xyz_columns(df)
    if x_col and y_col and z_col:
        x = pd.to_numeric(df[x_col], errors="coerce")
        y = pd.to_numeric(df[y_col], errors="coerce")
        z = pd.to_numeric(df[z_col], errors="coerce")
        return np.sqrt(x**2 + y**2 + z**2).interpolate().bfill().ffill().values

    numeric_cols = []
    for c in df.columns:
        if c == "time_s":
            continue
        s = pd.to_numeric(df[c], errors="coerce")
        if s.notna().sum() > 0.8 * len(df):
            numeric_cols.append(c)

    if not numeric_cols:
        raise ValueError("Could not find a main signal column.")

    return pd.to_numeric(df[numeric_cols[0]], errors="coerce").interpolate().bfill().ffill().values


# ============================================================
# GPS / LOCATION
# ============================================================

def find_lat_lon_columns(df: pd.DataFrame) -> Tuple[Optional[str], Optional[str]]:
    lat_candidates = [c for c in df.columns if "lat" in c]
    lon_candidates = [c for c in df.columns if "lon" in c or "lng" in c]

    lat_col = lat_candidates[0] if lat_candidates else None
    lon_col = lon_candidates[0] if lon_candidates else None
    return lat_col, lon_col


def find_speed_column(df: pd.DataFrame) -> Optional[str]:
    candidates = [
        "speed",
        "speed_m_s",
        "speed_mps",
        "velocity",
        "ground_speed",
    ]
    for c in candidates:
        if c in df.columns:
            return c

    for c in df.columns:
        if "speed" in c:
            return c
    return None


def haversine_m(lat1, lon1, lat2, lon2) -> float:
    r = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlambda = math.radians(lon2 - lon1)

    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlambda / 2) ** 2
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(max(1e-12, 1 - a)))
    return r * c


def compute_location_metrics(location_df: Optional[pd.DataFrame]) -> Dict[str, object]:
    results: Dict[str, object] = {
        "gps_available": False,
        "distance_m": np.nan,
        "moving_distance_m": np.nan,
        "gps_avg_speed_mps": np.nan,
        "gps_avg_pace_min_per_km": np.nan,
        "gps_moving_time_s": np.nan,
        "gps_total_time_s": np.nan,
        "speed_series_time_s": np.array([]),
        "speed_series_mps": np.array([]),
        "location_df_clean": None,
    }

    if location_df is None or location_df.empty:
        return results

    df = location_df.copy()
    lat_col, lon_col = find_lat_lon_columns(df)
    speed_col = find_speed_column(df)

    if lat_col is None or lon_col is None:
        return results

    df[lat_col] = pd.to_numeric(df[lat_col], errors="coerce")
    df[lon_col] = pd.to_numeric(df[lon_col], errors="coerce")
    df = df.dropna(subset=["time_s", lat_col, lon_col]).reset_index(drop=True)

    if len(df) < 2:
        return results

    segment_distances = []
    for i in range(1, len(df)):
        d = haversine_m(
            df.loc[i - 1, lat_col],
            df.loc[i - 1, lon_col],
            df.loc[i, lat_col],
            df.loc[i, lon_col],
        )
        segment_distances.append(d)

    segment_distances = np.array([0.0] + segment_distances)
    df["segment_distance_m"] = segment_distances
    df["cum_distance_m"] = df["segment_distance_m"].cumsum()

    dt = df["time_s"].diff().fillna(0.0).values
    computed_speed = np.divide(
        df["segment_distance_m"].values,
        np.where(dt > 0, dt, np.nan),
    )

    if speed_col is not None:
        raw_speed = pd.to_numeric(df[speed_col], errors="coerce").values
        speed_mps = np.where(np.isfinite(raw_speed), raw_speed, computed_speed)
    else:
        speed_mps = computed_speed

    speed_mps = np.clip(speed_mps, 0, MAX_REASONABLE_SPEED_MPS)
    speed_mps = pd.Series(speed_mps).interpolate().bfill().ffill().values

    moving_mask = speed_mps >= GPS_MIN_MOVING_SPEED_MPS
    moving_distance = float(df.loc[moving_mask, "segment_distance_m"].sum())
    moving_time = float(np.sum(dt[moving_mask])) if len(dt) == len(moving_mask) else np.nan

    total_distance = float(df["segment_distance_m"].sum())
    total_time = float(df["time_s"].iloc[-1] - df["time_s"].iloc[0])

    avg_speed = total_distance / total_time if total_time > 0 else np.nan
    avg_pace = (1000.0 / avg_speed) / 60.0 if np.isfinite(avg_speed) and avg_speed > 0 else np.nan

    results.update({
        "gps_available": True,
        "distance_m": total_distance,
        "moving_distance_m": moving_distance,
        "gps_avg_speed_mps": avg_speed,
        "gps_avg_pace_min_per_km": avg_pace,
        "gps_moving_time_s": moving_time,
        "gps_total_time_s": total_time,
        "speed_series_time_s": df["time_s"].values,
        "speed_series_mps": speed_mps,
        "location_df_clean": df,
    })
    return results


# ============================================================
# LOADING
# ============================================================

def load_sensor_file(data_dir: Path, key: str) -> Optional[pd.DataFrame]:
    path = data_dir / FILE_NAMES[key]
    df = safe_read_csv(path)
    if df is None or df.empty:
        return None
    df = normalize_columns(df)
    df = parse_time_series(df)
    return df


def load_all_data(data_dir: Path) -> Dict[str, Optional[pd.DataFrame]]:
    out: Dict[str, Optional[pd.DataFrame]] = {}
    for key in FILE_NAMES:
        try:
            out[key] = load_sensor_file(data_dir, key)
        except Exception as e:
            print(f"[WARN] Could not load {key}: {e}")
            out[key] = None
    return out


def trim_df_to_window(df: Optional[pd.DataFrame], start_time: float, end_time: float) -> Optional[pd.DataFrame]:
    if df is None or df.empty:
        return None
    out = df[(df["time_s"] >= start_time) & (df["time_s"] <= end_time)].copy()
    return out.reset_index(drop=True)


# ============================================================
# PEAK / STEP DETECTION
# ============================================================

def detect_peaks_simple(signal: np.ndarray, min_distance_samples: int, prominence: float) -> np.ndarray:
    peaks: List[int] = []
    last_peak = -min_distance_samples

    for i in range(1, len(signal) - 1):
        if i - last_peak < min_distance_samples:
            continue

        is_peak = signal[i] > signal[i - 1] and signal[i] >= signal[i + 1]
        if not is_peak:
            continue

        left = signal[max(0, i - min_distance_samples):i]
        right = signal[i + 1:min(len(signal), i + 1 + min_distance_samples)]

        left_min = np.min(left) if len(left) else signal[i]
        right_min = np.min(right) if len(right) else signal[i]
        local_prom = signal[i] - max(left_min, right_min)

        if local_prom >= prominence:
            peaks.append(i)
            last_peak = i

    return np.array(peaks, dtype=int)


# ============================================================
# ACTIVE RUN WINDOW DETECTION
# ============================================================

def resample_series_to_reference(
    source_time_s: np.ndarray,
    source_values: np.ndarray,
    target_time_s: np.ndarray
) -> np.ndarray:
    valid = np.isfinite(source_time_s) & np.isfinite(source_values)
    if valid.sum() < 2:
        return np.full_like(target_time_s, np.nan, dtype=float)
    return np.interp(target_time_s, source_time_s[valid], source_values[valid])


def find_active_running_window(
    time_s: np.ndarray,
    signal: np.ndarray,
    fs: float,
    gps_time_s: Optional[np.ndarray] = None,
    gps_speed_mps: Optional[np.ndarray] = None,
) -> Tuple[int, int, np.ndarray, float, np.ndarray]:
    smooth_window = max(3, int(fs * ACTIVE_SMOOTH_SEC))
    smoothed = moving_average(signal, smooth_window)

    activity_window = max(5, int(fs * ACTIVE_STD_WINDOW_SEC))
    activity_signal = moving_std(smoothed, activity_window)

    baseline_n = max(10, int(len(activity_signal) * 0.10))
    baseline = activity_signal[:baseline_n]
    baseline_med = float(np.nanmedian(baseline))
    activity_max = float(np.nanmax(activity_signal))
    threshold = baseline_med + ACTIVE_THRESHOLD_FACTOR * (activity_max - baseline_med)

    imu_mask = activity_signal > threshold

    if gps_time_s is not None and gps_speed_mps is not None and len(gps_time_s) >= 2:
        gps_on_imu = resample_series_to_reference(gps_time_s, gps_speed_mps, time_s)
        gps_mask = gps_on_imu >= GPS_MIN_MOVING_SPEED_MPS
    else:
        gps_on_imu = np.full_like(time_s, np.nan, dtype=float)
        gps_mask = np.zeros_like(imu_mask, dtype=bool)

    combined_mask = imu_mask | gps_mask

    min_active_samples = max(1, int(MIN_ACTIVE_DURATION_SEC * fs))
    pad_samples = int(ACTIVE_PADDING_SEC * fs)

    best_start = 0
    best_end = len(signal) - 1
    best_len = 0

    start = None
    for i, is_active in enumerate(combined_mask):
        if is_active and start is None:
            start = i
        elif not is_active and start is not None:
            end = i - 1
            if end - start + 1 >= min_active_samples:
                seg_len = end - start + 1
                if seg_len > best_len:
                    best_len = seg_len
                    best_start = start
                    best_end = end
            start = None

    if start is not None:
        end = len(combined_mask) - 1
        if end - start + 1 >= min_active_samples:
            seg_len = end - start + 1
            if seg_len > best_len:
                best_len = seg_len
                best_start = start
                best_end = end

    best_start = max(0, best_start - pad_samples)
    best_end = min(len(signal) - 1, best_end + pad_samples)

    return best_start, best_end, activity_signal, threshold, gps_on_imu


# ============================================================
# RUN ANALYSIS
# ============================================================

def analyze_run(
    total_acc: pd.DataFrame,
    accel: Optional[pd.DataFrame],
    gyro: Optional[pd.DataFrame],
    gravity: Optional[pd.DataFrame],
    orientation: Optional[pd.DataFrame],
    location: Optional[pd.DataFrame],
) -> Dict[str, object]:
    results: Dict[str, object] = {}

    full_time_s = total_acc["time_s"].values
    fs = estimate_sampling_rate(total_acc["time_s"])
    full_duration_s = float(full_time_s[-1] - full_time_s[0]) if len(full_time_s) > 1 else 0.0

    full_raw_signal = choose_main_signal(total_acc, "total_acceleration_mag")

    gps_metrics = compute_location_metrics(location)

    active_start_idx, active_end_idx, activity_signal, activity_threshold, gps_speed_on_imu = find_active_running_window(
        time_s=full_time_s,
        signal=full_raw_signal,
        fs=fs,
        gps_time_s=gps_metrics["speed_series_time_s"] if gps_metrics["gps_available"] else None,
        gps_speed_mps=gps_metrics["speed_series_mps"] if gps_metrics["gps_available"] else None,
    )

    active_start_time = float(full_time_s[active_start_idx])
    active_end_time = float(full_time_s[active_end_idx])

    total_acc_active = trim_df_to_window(total_acc, active_start_time, active_end_time)
    accel_active = trim_df_to_window(accel, active_start_time, active_end_time)
    gyro_active = trim_df_to_window(gyro, active_start_time, active_end_time)
    gravity_active = trim_df_to_window(gravity, active_start_time, active_end_time)
    orientation_active = trim_df_to_window(orientation, active_start_time, active_end_time)
    location_active = trim_df_to_window(location, active_start_time, active_end_time)

    if total_acc_active is None or total_acc_active.empty:
        raise ValueError("Active running window is empty.")

    time_s = total_acc_active["time_s"].values
    duration_s = float(time_s[-1] - time_s[0]) if len(time_s) > 1 else 0.0

    raw_signal = choose_main_signal(total_acc_active, "total_acceleration_mag")
    detrended_signal = raw_signal - moving_median(raw_signal, max(5, int(fs * 0.45)))
    smooth_signal = moving_average(detrended_signal, max(3, int(fs * STEP_SMOOTH_SEC)))

    signal_std = float(np.std(smooth_signal))
    prominence = max(0.01, signal_std * STEP_PROMINENCE_FACTOR)
    min_distance_samples = max(1, int(MIN_STEP_DISTANCE_SEC * fs))

    peaks = detect_peaks_simple(
        signal=smooth_signal,
        min_distance_samples=min_distance_samples,
        prominence=prominence,
    )

    peak_times = time_s[peaks] if len(peaks) else np.array([])
    step_count = int(len(peaks))
    cadence_spm = float(step_count / duration_s * 60.0) if duration_s > 0 else np.nan

    results["sampling_rate_hz"] = float(fs)
    results["full_duration_s"] = full_duration_s
    results["active_start_time_s"] = active_start_time
    results["active_end_time_s"] = active_end_time
    results["active_duration_s"] = duration_s
    results["trimmed_off_s"] = max(0.0, full_duration_s - duration_s)

    results["step_count"] = step_count
    results["cadence_spm"] = cadence_spm
    results["peak_indices"] = peaks
    results["peak_times_s"] = peak_times
    results["raw_signal"] = raw_signal
    results["smooth_signal"] = smooth_signal
    results["time_s"] = time_s
    results["full_time_s"] = full_time_s
    results["full_raw_signal"] = full_raw_signal
    results["activity_signal"] = activity_signal
    results["activity_threshold"] = activity_threshold
    results["active_start_idx"] = active_start_idx
    results["active_end_idx"] = active_end_idx
    results["gps_speed_on_imu"] = gps_speed_on_imu

    # --------------------------------------------------------
    # Step timing
    # --------------------------------------------------------
    if len(peak_times) >= 2:
        step_intervals = np.diff(peak_times)
        results["step_interval_mean_s"] = float(np.mean(step_intervals))
        results["step_interval_std_s"] = float(np.std(step_intervals))
        results["step_interval_cv_pct"] = float(np.std(step_intervals) / np.mean(step_intervals) * 100.0) if np.mean(step_intervals) > 0 else np.nan
    else:
        step_intervals = np.array([])
        results["step_interval_mean_s"] = np.nan
        results["step_interval_std_s"] = np.nan
        results["step_interval_cv_pct"] = np.nan

    # --------------------------------------------------------
    # Impact proxy
    # --------------------------------------------------------
    if len(peaks):
        impacts = smooth_signal[peaks]
        results["impact_mean"] = float(np.mean(impacts))
        results["impact_std"] = float(np.std(impacts))
        results["impact_cv_pct"] = float(np.std(impacts) / abs(np.mean(impacts)) * 100.0) if np.mean(impacts) != 0 else np.nan
        results["impact_max"] = float(np.max(impacts))
    else:
        impacts = np.array([])
        results["impact_mean"] = np.nan
        results["impact_std"] = np.nan
        results["impact_cv_pct"] = np.nan
        results["impact_max"] = np.nan

    # --------------------------------------------------------
    # Smoothness proxy
    # --------------------------------------------------------
    local_std = moving_std(smooth_signal, max(5, int(fs * 1.0)))
    results["smoothness_proxy_mean"] = float(np.mean(local_std))
    results["smoothness_proxy_std"] = float(np.std(local_std))

    # --------------------------------------------------------
    # Gyro stability / control
    # --------------------------------------------------------
    gyro_motion_std = np.nan
    gyro_peak_mean = np.nan
    gyro_peak_cv_pct = np.nan

    if gyro_active is not None:
        gyro_signal = choose_main_signal(gyro_active, "gyroscope_mag")
        gyro_smooth = moving_average(gyro_signal, max(3, int(fs * 0.08)))
        gyro_motion_std = float(np.std(gyro_smooth))

        if len(peaks):
            gyro_on_acc_time = resample_series_to_reference(
                gyro_active["time_s"].values,
                gyro_smooth,
                time_s,
            )
            gyro_at_steps = gyro_on_acc_time[peaks]
            if len(gyro_at_steps):
                gyro_peak_mean = float(np.mean(gyro_at_steps))
                gyro_peak_cv_pct = float(np.std(gyro_at_steps) / np.mean(gyro_at_steps) * 100.0) if np.mean(gyro_at_steps) > 0 else np.nan

    results["gyro_motion_std"] = gyro_motion_std
    results["gyro_peak_mean"] = gyro_peak_mean
    results["gyro_peak_cv_pct"] = gyro_peak_cv_pct

    # --------------------------------------------------------
    # Start vs end drift
    # --------------------------------------------------------
    n = len(smooth_signal)
    start_idx, end_idx = segment_indices(n, START_FRACTION, END_FRACTION)

    start_signal = smooth_signal[start_idx]
    end_signal = smooth_signal[end_idx]

    results["start_signal_mean"] = float(np.mean(start_signal))
    results["end_signal_mean"] = float(np.mean(end_signal))
    results["start_signal_std"] = float(np.std(start_signal))
    results["end_signal_std"] = float(np.std(end_signal))
    results["signal_mean_change_pct"] = percent_change(results["start_signal_mean"], results["end_signal_mean"])
    results["signal_std_change_pct"] = percent_change(results["start_signal_std"], results["end_signal_std"])

    if len(peaks):
        peak_mask_start = peaks < start_idx.stop
        peak_mask_end = peaks >= end_idx.start

        start_impacts = smooth_signal[peaks[peak_mask_start]] if np.any(peak_mask_start) else np.array([])
        end_impacts = smooth_signal[peaks[peak_mask_end]] if np.any(peak_mask_end) else np.array([])

        results["start_impact_mean"] = float(np.mean(start_impacts)) if len(start_impacts) else np.nan
        results["end_impact_mean"] = float(np.mean(end_impacts)) if len(end_impacts) else np.nan
        results["impact_mean_change_pct"] = percent_change(results["start_impact_mean"], results["end_impact_mean"])

        results["start_impact_cv_pct"] = float(np.std(start_impacts) / abs(np.mean(start_impacts)) * 100.0) if len(start_impacts) >= 2 and np.mean(start_impacts) != 0 else np.nan
        results["end_impact_cv_pct"] = float(np.std(end_impacts) / abs(np.mean(end_impacts)) * 100.0) if len(end_impacts) >= 2 and np.mean(end_impacts) != 0 else np.nan
        results["impact_cv_change_pct"] = percent_change(results["start_impact_cv_pct"], results["end_impact_cv_pct"])
    else:
        results["start_impact_mean"] = np.nan
        results["end_impact_mean"] = np.nan
        results["impact_mean_change_pct"] = np.nan
        results["start_impact_cv_pct"] = np.nan
        results["end_impact_cv_pct"] = np.nan
        results["impact_cv_change_pct"] = np.nan

    if len(peak_times) >= 4:
        start_peak_times = peak_times[peak_times < time_s[start_idx.stop - 1]]
        end_peak_times = peak_times[peak_times >= time_s[end_idx.start]]

        if len(start_peak_times) >= 2:
            start_intervals = np.diff(start_peak_times)
            start_interval_mean = float(np.mean(start_intervals))
            start_interval_cv = float(np.std(start_intervals) / np.mean(start_intervals) * 100.0) if np.mean(start_intervals) > 0 else np.nan
        else:
            start_interval_mean = np.nan
            start_interval_cv = np.nan

        if len(end_peak_times) >= 2:
            end_intervals = np.diff(end_peak_times)
            end_interval_mean = float(np.mean(end_intervals))
            end_interval_cv = float(np.std(end_intervals) / np.mean(end_intervals) * 100.0) if np.mean(end_intervals) > 0 else np.nan
        else:
            end_interval_mean = np.nan
            end_interval_cv = np.nan

        results["start_step_interval_mean_s"] = start_interval_mean
        results["end_step_interval_mean_s"] = end_interval_mean
        results["step_interval_mean_change_pct"] = percent_change(start_interval_mean, end_interval_mean)

        results["start_step_interval_cv_pct"] = start_interval_cv
        results["end_step_interval_cv_pct"] = end_interval_cv
        results["step_interval_cv_change_pct"] = percent_change(start_interval_cv, end_interval_cv)
    else:
        results["start_step_interval_mean_s"] = np.nan
        results["end_step_interval_mean_s"] = np.nan
        results["step_interval_mean_change_pct"] = np.nan
        results["start_step_interval_cv_pct"] = np.nan
        results["end_step_interval_cv_pct"] = np.nan
        results["step_interval_cv_change_pct"] = np.nan

    # --------------------------------------------------------
    # GPS metrics inside active window
    # --------------------------------------------------------
    active_gps_metrics = compute_location_metrics(location_active)

    results["gps_available"] = active_gps_metrics["gps_available"]
    results["distance_m"] = active_gps_metrics["distance_m"]
    results["moving_distance_m"] = active_gps_metrics["moving_distance_m"]
    results["gps_avg_speed_mps"] = active_gps_metrics["gps_avg_speed_mps"]
    results["gps_avg_pace_min_per_km"] = active_gps_metrics["gps_avg_pace_min_per_km"]
    results["gps_moving_time_s"] = active_gps_metrics["gps_moving_time_s"]
    results["gps_total_time_s"] = active_gps_metrics["gps_total_time_s"]

    if np.isfinite(results["distance_m"]) and step_count > 0:
        results["stride_length_m"] = float(results["distance_m"] / step_count)
    else:
        results["stride_length_m"] = np.nan

    # --------------------------------------------------------
    # Orientation / gravity rough stability proxies
    # --------------------------------------------------------
    gravity_std = np.nan
    orientation_std = np.nan

    if gravity_active is not None:
        gravity_signal = choose_main_signal(gravity_active, "gravity_mag")
        gravity_std = float(np.std(moving_average(gravity_signal, max(3, int(fs * 0.15)))))

    if orientation_active is not None:
        try:
            ori_signal = choose_main_signal(orientation_active, "orientation_mag")
            orientation_std = float(np.std(moving_average(ori_signal, max(3, int(fs * 0.15)))))
        except Exception:
            orientation_std = np.nan

    results["gravity_motion_std"] = gravity_std
    results["orientation_motion_std"] = orientation_std

    # --------------------------------------------------------
    # Scores
    # --------------------------------------------------------
    cadence_score = normalize_score(abs(results["step_interval_cv_pct"]), good=2.0, bad=14.0)
    impact_score = normalize_score(abs(results["impact_cv_pct"]), good=5.0, bad=35.0)
    smoothness_score = normalize_score(results["smoothness_proxy_mean"], good=0.25, bad=2.2)
    control_score = normalize_score(gyro_motion_std, good=0.6, bad=6.0) if np.isfinite(gyro_motion_std) else np.nan

    score_parts = [cadence_score, impact_score, smoothness_score]
    if np.isfinite(control_score):
        score_parts.append(control_score)

    form_score = float(np.mean(score_parts)) if score_parts else np.nan

    if np.isfinite(results["impact_cv_change_pct"]) and np.isfinite(results["step_interval_cv_change_pct"]):
        fatigue_drift = np.mean([
            max(0.0, results["impact_cv_change_pct"]),
            max(0.0, results["step_interval_cv_change_pct"]),
        ])
    elif np.isfinite(results["impact_cv_change_pct"]):
        fatigue_drift = max(0.0, results["impact_cv_change_pct"])
    elif np.isfinite(results["step_interval_cv_change_pct"]):
        fatigue_drift = max(0.0, results["step_interval_cv_change_pct"])
    else:
        fatigue_drift = np.nan

    fatigue_drift_score = float(100.0 - min(100.0, fatigue_drift)) if np.isfinite(fatigue_drift) else np.nan

    results["cadence_score"] = cadence_score
    results["impact_consistency_score"] = impact_score
    results["smoothness_score"] = smoothness_score
    results["control_score"] = control_score
    results["form_score"] = form_score
    results["fatigue_drift_score"] = fatigue_drift_score

    # --------------------------------------------------------
    # Step-level table
    # --------------------------------------------------------
    step_table = pd.DataFrame()
    if len(peaks):
        step_table = pd.DataFrame({
            "step_index": np.arange(1, len(peaks) + 1),
            "time_s": time_s[peaks],
            "impact_proxy": smooth_signal[peaks],
        })

        if len(peaks) >= 2:
            intervals = np.diff(time_s[peaks])
            step_table["step_interval_s"] = np.nan
            step_table.loc[1:, "step_interval_s"] = intervals
            step_table["instant_cadence_spm"] = 60.0 / step_table["step_interval_s"]
        else:
            step_table["step_interval_s"] = np.nan
            step_table["instant_cadence_spm"] = np.nan

        if active_gps_metrics["gps_available"]:
            gps_speed_at_steps = resample_series_to_reference(
                active_gps_metrics["speed_series_time_s"],
                active_gps_metrics["speed_series_mps"],
                step_table["time_s"].values,
            )
            step_table["gps_speed_mps"] = gps_speed_at_steps
            step_table["gps_pace_min_per_km"] = np.where(
                gps_speed_at_steps > 0,
                (1000.0 / gps_speed_at_steps) / 60.0,
                np.nan,
            )
        else:
            step_table["gps_speed_mps"] = np.nan
            step_table["gps_pace_min_per_km"] = np.nan

    results["step_table"] = step_table

    # --------------------------------------------------------
    # Insights
    # --------------------------------------------------------
    insights: List[str] = []

    if np.isfinite(results["cadence_spm"]):
        if results["cadence_spm"] < 145:
            insights.append("Cadence looks low for running, which can mean overstriding or slow turnover.")
        elif results["cadence_spm"] <= 180:
            insights.append("Cadence is in a realistic running range.")
        else:
            insights.append("Cadence is very high, which may reflect quick turnover or some over-counted peaks.")

    if np.isfinite(results["impact_cv_pct"]):
        if results["impact_cv_pct"] < 8:
            insights.append("Landing impact is very consistent from step to step.")
        elif results["impact_cv_pct"] < 18:
            insights.append("Landing consistency is moderate.")
        else:
            insights.append("Landing impact varies a lot, which may suggest reduced stability or changing strike quality.")

    if np.isfinite(results["step_interval_cv_pct"]):
        if results["step_interval_cv_pct"] < 4:
            insights.append("Rhythm is very steady.")
        elif results["step_interval_cv_pct"] < 8:
            insights.append("Rhythm is fairly stable.")
        else:
            insights.append("Step timing is uneven.")

    if np.isfinite(results["impact_mean_change_pct"]):
        if results["impact_mean_change_pct"] > 8:
            insights.append("Impact rises toward the end, which can point to fatigue or harder landings.")
        elif results["impact_mean_change_pct"] < -8:
            insights.append("Impact drops toward the end.")
        else:
            insights.append("Impact stays fairly similar from start to finish.")

    if np.isfinite(results["step_interval_cv_change_pct"]):
        if results["step_interval_cv_change_pct"] > 10:
            insights.append("Step timing becomes less consistent later in the run.")
        elif results["step_interval_cv_change_pct"] < -10:
            insights.append("Step timing becomes more consistent later in the run.")

    if np.isfinite(results["stride_length_m"]):
        insights.append(f"Estimated stride length is about {results['stride_length_m']:.2f} m per detected step.")

    if np.isfinite(results["gps_avg_pace_min_per_km"]):
        insights.append(f"Average GPS pace in the active segment is about {results['gps_avg_pace_min_per_km']:.2f} min/km.")

    insights.append(f"Detected active running window: {active_start_time:.2f}s to {active_end_time:.2f}s.")

    if duration_s < 120:
        insights.append("This run segment is short, so fatigue conclusions are limited.")

    insights.append("With one phone on one shoe, you can estimate consistency and stability well, but not true left-vs-right asymmetry yet.")

    results["insights"] = insights
    return results


# ============================================================
# SAVE OUTPUTS
# ============================================================

def to_jsonable(value):
    if isinstance(value, dict):
        return {k: to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_jsonable(v) for v in value]
    if isinstance(value, tuple):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if isinstance(value, pd.DataFrame):
        return value.to_dict(orient="records")
    if isinstance(value, pd.Series):
        return value.to_dict()
    if isinstance(value, float):
        if np.isnan(value) or np.isinf(value):
            return None
        return value
    return value


def save_results(results: Dict[str, object]) -> None:
    summary_keys = [
        "sampling_rate_hz",
        "full_duration_s",
        "active_start_time_s",
        "active_end_time_s",
        "active_duration_s",
        "trimmed_off_s",
        "step_count",
        "cadence_spm",
        "step_interval_mean_s",
        "step_interval_std_s",
        "step_interval_cv_pct",
        "impact_mean",
        "impact_std",
        "impact_cv_pct",
        "impact_max",
        "smoothness_proxy_mean",
        "smoothness_proxy_std",
        "gyro_motion_std",
        "gyro_peak_mean",
        "gyro_peak_cv_pct",
        "gravity_motion_std",
        "orientation_motion_std",
        "distance_m",
        "moving_distance_m",
        "gps_avg_speed_mps",
        "gps_avg_pace_min_per_km",
        "gps_moving_time_s",
        "gps_total_time_s",
        "stride_length_m",
        "start_impact_mean",
        "end_impact_mean",
        "impact_mean_change_pct",
        "start_impact_cv_pct",
        "end_impact_cv_pct",
        "impact_cv_change_pct",
        "start_step_interval_mean_s",
        "end_step_interval_mean_s",
        "step_interval_mean_change_pct",
        "start_step_interval_cv_pct",
        "end_step_interval_cv_pct",
        "step_interval_cv_change_pct",
        "cadence_score",
        "impact_consistency_score",
        "smoothness_score",
        "control_score",
        "form_score",
        "fatigue_drift_score",
    ]

    metrics_df = pd.DataFrame({
        "metric": summary_keys,
        "value": [results.get(k, np.nan) for k in summary_keys],
    })
    metrics_df.to_csv(OUTPUT_DIR / "run_metrics.csv", index=False)

    step_table = results.get("step_table")
    if isinstance(step_table, pd.DataFrame) and not step_table.empty:
        step_table.to_csv(OUTPUT_DIR / "step_metrics.csv", index=False)

    summary_payload = {k: results.get(k) for k in summary_keys}
    summary_payload["insights"] = results.get("insights", [])
    with open(OUTPUT_DIR / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(to_jsonable(summary_payload), f, ensure_ascii=False, indent=2)


# ============================================================
# REPORT PRINTING
# ============================================================

def print_runform_summary(results: Dict[str, object]) -> None:
    print()
    print_line()
    print("RUNFORM SUMMARY")
    print_line()

    print_metric("Full recording duration", results["full_duration_s"], "sec")
    print_metric("Active segment start", results["active_start_time_s"], "sec")
    print_metric("Active segment end", results["active_end_time_s"], "sec")
    print_metric("Active running duration", results["active_duration_s"], "sec")
    print_metric("Trimmed inactive time", results["trimmed_off_s"], "sec")
    print_metric("Estimated step count", results["step_count"])
    print_metric("Estimated cadence", results["cadence_spm"], "spm")
    print_metric("Average step interval", results["step_interval_mean_s"], "sec")
    print_metric("Step interval variation", results["step_interval_cv_pct"], "%")
    print_metric("Average impact proxy", results["impact_mean"])
    print_metric("Impact variation", results["impact_cv_pct"], "%")
    print_metric("Gyro motion std", results["gyro_motion_std"])
    print_metric("Distance (GPS)", results["distance_m"], "m")
    print_metric("Average pace (GPS)", results["gps_avg_pace_min_per_km"], "min/km")
    print_metric("Stride length estimate", results["stride_length_m"], "m")
    print_metric("Form score", results["form_score"], "/100")
    print_metric("Fatigue drift score", results["fatigue_drift_score"], "/100")

    print()
    print_line()
    print("INTERPRETATION")
    print_line()
    if np.isfinite(results["form_score"]):
        print(f"Overall form: {score_label(float(results['form_score']))}")
    if np.isfinite(results["fatigue_drift_score"]):
        print(f"Fatigue drift: {score_label(float(results['fatigue_drift_score']))}")

    print()
    print_line()
    print("START VS END")
    print_line()
    print_metric("Impact change", results["impact_mean_change_pct"], "%")
    print_metric("Impact consistency change", results["impact_cv_change_pct"], "%")
    print_metric("Step interval change", results["step_interval_mean_change_pct"], "%")
    print_metric("Rhythm consistency change", results["step_interval_cv_change_pct"], "%")

    print()
    print_line()
    print("INSIGHTS")
    print_line()
    for item in results["insights"]:
        print(f"- {item}")


# ============================================================
# PLOTS
# ============================================================

def plot_activity_detection(results: Dict[str, object]) -> None:
    full_time_s = results["full_time_s"]
    full_raw_signal = results["full_raw_signal"]
    activity_signal = results["activity_signal"]
    threshold = results["activity_threshold"]
    active_start_idx = results["active_start_idx"]
    active_end_idx = results["active_end_idx"]
    gps_speed_on_imu = results["gps_speed_on_imu"]

    fig, ax1 = plt.subplots(figsize=(14, 6))
    ax1.plot(full_time_s, full_raw_signal, label="Raw motion signal")
    ax1.axvspan(full_time_s[active_start_idx], full_time_s[active_end_idx], alpha=0.2, label="Detected running window")
    ax1.set_xlabel("Time (s)")
    ax1.set_ylabel("Motion")

    ax2 = ax1.twinx()
    ax2.plot(full_time_s, activity_signal, linestyle="--", label="IMU activity level")
    ax2.axhline(threshold, linestyle=":", label="Activity threshold")
    if np.isfinite(gps_speed_on_imu).any():
        ax2.plot(full_time_s, gps_speed_on_imu, linestyle="-.", label="GPS speed on IMU timeline")
    ax2.set_ylabel("Activity / speed")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left")

    plt.title("RunForm - Active Running Window Detection")
    plt.grid(True, alpha=0.3)
    save_or_show_plot("01_activity_detection.png")


def plot_step_detection(results: Dict[str, object]) -> None:
    time_s = results["time_s"]
    smooth_signal = results["smooth_signal"]
    peaks = results["peak_indices"]

    plt.figure(figsize=(14, 6))
    plt.plot(time_s, smooth_signal, label="Smoothed step signal")
    if len(peaks):
        plt.scatter(time_s[peaks], smooth_signal[peaks], s=18, label="Detected steps")
    plt.xlabel("Time (s)")
    plt.ylabel("Signal")
    plt.title("RunForm - Step Detection")
    plt.legend()
    plt.grid(True, alpha=0.3)
    save_or_show_plot("02_step_detection.png")


def plot_impacts(results: Dict[str, object]) -> None:
    peaks = results["peak_indices"]
    time_s = results["time_s"]
    smooth_signal = results["smooth_signal"]

    if len(peaks) == 0:
        return

    peak_times = time_s[peaks]
    impacts = smooth_signal[peaks]

    plt.figure(figsize=(14, 6))
    plt.plot(peak_times, impacts, marker="o", linewidth=1)
    plt.xlabel("Time (s)")
    plt.ylabel("Impact proxy")
    plt.title("RunForm - Impact Per Step")
    plt.grid(True, alpha=0.3)
    save_or_show_plot("03_impact_per_step.png")


def plot_step_intervals(results: Dict[str, object]) -> None:
    peaks = results["peak_indices"]
    time_s = results["time_s"]

    if len(peaks) < 2:
        return

    peak_times = time_s[peaks]
    intervals = np.diff(peak_times)
    interval_times = peak_times[1:]

    plt.figure(figsize=(14, 6))
    plt.plot(interval_times, intervals, marker="o", linewidth=1)
    plt.xlabel("Time (s)")
    plt.ylabel("Step interval (s)")
    plt.title("RunForm - Step Interval Over Time")
    plt.grid(True, alpha=0.3)
    save_or_show_plot("04_step_interval.png")


def plot_gps_speed(results: Dict[str, object], location_active: Optional[pd.DataFrame]) -> None:
    if location_active is None or location_active.empty:
        return

    gps_metrics = compute_location_metrics(location_active)
    if not gps_metrics["gps_available"]:
        return

    time_s = gps_metrics["speed_series_time_s"]
    speed_mps = gps_metrics["speed_series_mps"]

    plt.figure(figsize=(14, 6))
    plt.plot(time_s, speed_mps)
    plt.xlabel("Time (s)")
    plt.ylabel("Speed (m/s)")
    plt.title("RunForm - GPS Speed")
    plt.grid(True, alpha=0.3)
    save_or_show_plot("05_gps_speed.png")


def plot_gps_path(location_active: Optional[pd.DataFrame]) -> None:
    if location_active is None or location_active.empty:
        return

    df = location_active.copy()
    lat_col, lon_col = find_lat_lon_columns(df)
    if lat_col is None or lon_col is None:
        return

    plt.figure(figsize=(8, 8))
    plt.plot(df[lon_col], df[lat_col], marker="o", markersize=2)
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title("RunForm - GPS Path")
    plt.grid(True, alpha=0.3)
    save_or_show_plot("06_gps_path.png")


# ============================================================
# MAIN
# ============================================================

def main() -> None:
    ensure_output_dir()

    if not DATA_DIR.exists():
        print(f"[ERROR] Data folder not found: {DATA_DIR.resolve()}")
        sys.exit(1)

    print_line()
    print("LOADING DATA")
    print_line()

    data = load_all_data(DATA_DIR)

    total_acc = prepare_motion_dataframe(data.get("total_acceleration"), "total_acceleration")
    accel = prepare_motion_dataframe(data.get("accelerometer"), "accelerometer")
    gyro = prepare_motion_dataframe(data.get("gyroscope"), "gyroscope")
    gravity = prepare_motion_dataframe(data.get("gravity"), "gravity")
    orientation = prepare_motion_dataframe(data.get("orientation"), "orientation")
    location = data.get("location")

    if total_acc is None:
        print("[ERROR] TotalAcceleration.csv is required.")
        sys.exit(1)

    results = analyze_run(
        total_acc=total_acc,
        accel=accel,
        gyro=gyro,
        gravity=gravity,
        orientation=orientation,
        location=location,
    )

    save_results(results)
    print_runform_summary(results)

    active_start = results["active_start_time_s"]
    active_end = results["active_end_time_s"]
    location_active = trim_df_to_window(location, active_start, active_end)

    plot_activity_detection(results)
    plot_step_detection(results)
    plot_impacts(results)
    plot_step_intervals(results)
    plot_gps_speed(results, location_active)
    plot_gps_path(location_active)

    print()
    print(f"[DONE] Outputs saved to: {OUTPUT_DIR.resolve()}")
    print("[DONE] Main files:")
    print("       - run_summary.json")
    print("       - run_metrics.csv")
    print("       - step_metrics.csv")
    print("       - plots (*.png)")


if __name__ == "__main__":
    main()