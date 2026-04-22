import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# =========================
# USER SETTINGS
# =========================
CSV_FILE = rf"C:\Projects\Run_Form\CSV\run_20260422_142816.csv"   # change to your actual file name if needed

# Peak detection settings
MIN_STEP_GAP_SEC = 0.30       # minimum time between steps (~200 spm max)
SMOOTH_WINDOW_SEC = 0.12      # smoothing window for magnitude
PEAK_STD_FACTOR = 0.60        # threshold = mean + factor * std
START_END_FRACTION = 0.20     # compare first 20% vs last 20%


# =========================
# HELPERS
# =========================
def moving_average(signal: np.ndarray, window_size: int) -> np.ndarray:
    """Simple centered moving average."""
    if window_size <= 1:
        return signal.copy()

    kernel = np.ones(window_size) / window_size
    return np.convolve(signal, kernel, mode="same")


def detect_peaks_simple(signal: np.ndarray, min_distance_samples: int, threshold: float) -> np.ndarray:
    """
    Simple local-max peak detector without scipy.
    A point is a peak if:
    - above threshold
    - larger than neighbors
    - far enough from previous accepted peak
    """
    peaks = []
    last_peak = -min_distance_samples

    for i in range(1, len(signal) - 1):
        if signal[i] > threshold and signal[i] > signal[i - 1] and signal[i] >= signal[i + 1]:
            if i - last_peak >= min_distance_samples:
                peaks.append(i)
                last_peak = i

    return np.array(peaks, dtype=int)


def robust_read_csv(csv_path: Path) -> pd.DataFrame:
    """
    Reads CSV safely and keeps only needed columns.
    """
    df = pd.read_csv(csv_path)

    expected = ["t_ms", "x", "y", "z"]
    missing = [c for c in expected if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Expected columns: {expected}")

    df = df[expected].copy()

    # Convert to numeric, drop bad rows
    for col in expected:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df.dropna().reset_index(drop=True)

    if len(df) < 10:
        raise ValueError("Not enough valid data rows after cleaning.")

    return df


def estimate_sample_rate(t_sec: np.ndarray) -> float:
    dt = np.diff(t_sec)
    dt = dt[dt > 0]
    if len(dt) == 0:
        raise ValueError("Invalid timestamps: all diffs are zero or negative.")
    return 1.0 / np.median(dt)


def print_summary(summary: dict):
    print("\n" + "=" * 72)
    print("RUNFORM V1 ANALYSIS SUMMARY")
    print("=" * 72)
    for key, value in summary.items():
        print(f"{key:<40} {value}")
    print("=" * 72 + "\n")


def safe_float(x, digits=2):
    if pd.isna(x):
        return "nan"
    return f"{x:.{digits}f}"


# =========================
# MAIN ANALYSIS
# =========================
def main():
    csv_path = Path(CSV_FILE)

    if not csv_path.exists():
        print(f"[ERROR] File not found: {csv_path.resolve()}")
        print("Change CSV_FILE at the top of the script to your actual CSV file.")
        sys.exit(1)

    # Load data
    df = robust_read_csv(csv_path)

    # Time
    df["t_sec"] = df["t_ms"] / 1000.0
    df = df.sort_values("t_sec").reset_index(drop=True)

    # Remove duplicate timestamps if any
    df = df.loc[df["t_sec"].diff().fillna(1) > 0].reset_index(drop=True)

    # Estimate sample rate
    fs = estimate_sample_rate(df["t_sec"].values)
    duration_sec = df["t_sec"].iloc[-1] - df["t_sec"].iloc[0]

    # Raw acceleration
    x = df["x"].values.astype(float)
    y = df["y"].values.astype(float)
    z = df["z"].values.astype(float)
    t = df["t_sec"].values.astype(float)

    # Magnitude
    mag = np.sqrt(x**2 + y**2 + z**2)
    df["mag"] = mag

    # Remove baseline gravity-ish component by subtracting rolling mean
    smooth_window_samples = max(3, int(SMOOTH_WINDOW_SEC * fs))
    mag_smooth = moving_average(mag, smooth_window_samples)
    mag_hp = mag - moving_average(mag, max(smooth_window_samples * 3, 5))

    df["mag_smooth"] = mag_smooth
    df["mag_hp"] = mag_hp

    # Peak detection on high-passed magnitude
    threshold = np.mean(mag_hp) + PEAK_STD_FACTOR * np.std(mag_hp)
    min_distance_samples = max(1, int(MIN_STEP_GAP_SEC * fs))
    peak_indices = detect_peaks_simple(mag_hp, min_distance_samples, threshold)

    peak_times = t[peak_indices]
    peak_values = mag_hp[peak_indices]

    # Step metrics
    step_count = len(peak_indices)

    if duration_sec > 0:
        cadence_spm = (step_count / duration_sec) * 60.0
    else:
        cadence_spm = float("nan")

    if step_count >= 2:
        step_intervals = np.diff(peak_times)
        mean_step_interval = np.mean(step_intervals)
        std_step_interval = np.std(step_intervals)
        cv_step_interval = (std_step_interval / mean_step_interval) * 100 if mean_step_interval > 0 else float("nan")
    else:
        step_intervals = np.array([])
        mean_step_interval = float("nan")
        std_step_interval = float("nan")
        cv_step_interval = float("nan")

    # Impact proxy using detected peaks on high-passed magnitude
    if len(peak_values) > 0:
        mean_impact = np.mean(peak_values)
        max_impact = np.max(peak_values)
        impact_std = np.std(peak_values)
    else:
        mean_impact = float("nan")
        max_impact = float("nan")
        impact_std = float("nan")

    # Start vs end comparison
    n = len(df)
    seg_len = max(5, int(n * START_END_FRACTION))

    start_seg = df.iloc[:seg_len]
    end_seg = df.iloc[-seg_len:]

    start_mag_hp_mean = start_seg["mag_hp"].mean()
    end_mag_hp_mean = end_seg["mag_hp"].mean()

    start_mag_hp_std = start_seg["mag_hp"].std()
    end_mag_hp_std = end_seg["mag_hp"].std()

    # Compare peak-based impact in first vs last segment
    start_mask = peak_times <= start_seg["t_sec"].iloc[-1]
    end_mask = peak_times >= end_seg["t_sec"].iloc[0]

    start_peaks = peak_values[start_mask]
    end_peaks = peak_values[end_mask]

    start_peak_mean = np.mean(start_peaks) if len(start_peaks) > 0 else float("nan")
    end_peak_mean = np.mean(end_peaks) if len(end_peaks) > 0 else float("nan")

    # Simple fatigue-ish indicators
    impact_change_pct = (
        ((end_peak_mean - start_peak_mean) / start_peak_mean) * 100
        if not np.isnan(start_peak_mean) and start_peak_mean != 0 and not np.isnan(end_peak_mean)
        else float("nan")
    )

    variability_change_pct = (
        ((end_mag_hp_std - start_mag_hp_std) / start_mag_hp_std) * 100
        if start_mag_hp_std != 0 and not np.isnan(start_mag_hp_std) and not np.isnan(end_mag_hp_std)
        else float("nan")
    )

    # Summary
    summary = {
        "File": csv_path.name,
        "Samples": len(df),
        "Duration (sec)": safe_float(duration_sec, 2),
        "Estimated sample rate (Hz)": safe_float(fs, 2),
        "Detected steps": step_count,
        "Estimated cadence (spm)": safe_float(cadence_spm, 1),
        "Mean step interval (sec)": safe_float(mean_step_interval, 3),
        "Step interval std (sec)": safe_float(std_step_interval, 3),
        "Step interval CV (%)": safe_float(cv_step_interval, 2),
        "Mean impact proxy": safe_float(mean_impact, 2),
        "Max impact proxy": safe_float(max_impact, 2),
        "Impact variability": safe_float(impact_std, 2),
        "Start peak mean": safe_float(start_peak_mean, 2),
        "End peak mean": safe_float(end_peak_mean, 2),
        "Impact change start→end (%)": safe_float(impact_change_pct, 2),
        "Signal variability change start→end (%)": safe_float(variability_change_pct, 2),
    }

    print_summary(summary)

    # =========================
    # PLOTS
    # =========================

    # Plot 1: Raw X/Y/Z
    plt.figure(figsize=(14, 5))
    plt.plot(t, x, label="X")
    plt.plot(t, y, label="Y")
    plt.plot(t, z, label="Z")
    plt.title("Raw Accelerometer Axes")
    plt.xlabel("Time (s)")
    plt.ylabel("Raw Acceleration")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Plot 2: Magnitude and smoothed
    plt.figure(figsize=(14, 5))
    plt.plot(t, mag, label="Magnitude", alpha=0.7)
    plt.plot(t, mag_smooth, label="Smoothed magnitude", linewidth=2)
    plt.title("Acceleration Magnitude")
    plt.xlabel("Time (s)")
    plt.ylabel("Magnitude")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Plot 3: High-passed magnitude + detected steps
    plt.figure(figsize=(14, 5))
    plt.plot(t, mag_hp, label="High-passed magnitude")
    plt.axhline(threshold, linestyle="--", label=f"Threshold = {threshold:.2f}")
    if len(peak_indices) > 0:
        plt.scatter(peak_times, peak_values, label="Detected steps")
    plt.title("Step Detection from High-Passed Magnitude")
    plt.xlabel("Time (s)")
    plt.ylabel("High-passed magnitude")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    # Plot 4: Step intervals over time
    if len(step_intervals) > 0:
        plt.figure(figsize=(14, 5))
        plt.plot(peak_times[1:], step_intervals, marker="o")
        plt.title("Step Intervals Over Time")
        plt.xlabel("Time (s)")
        plt.ylabel("Step interval (s)")
        plt.grid(True)
        plt.tight_layout()

    # Plot 5: Start vs End peak comparison
    if len(start_peaks) > 0 or len(end_peaks) > 0:
        plt.figure(figsize=(10, 5))
        labels = []
        values = []

        if len(start_peaks) > 0:
            labels.append("Start")
            values.append(np.mean(start_peaks))
        if len(end_peaks) > 0:
            labels.append("End")
            values.append(np.mean(end_peaks))

        plt.bar(labels, values)
        plt.title("Average Step Impact Proxy: Start vs End")
        plt.ylabel("Mean detected peak")
        plt.grid(True, axis="y")
        plt.tight_layout()

    plt.show()

    # Optional export of cleaned data
    output_cleaned = csv_path.with_name(csv_path.stem + "_processed.csv")
    df.to_csv(output_cleaned, index=False)
    print(f"Processed file saved: {output_cleaned}")


if __name__ == "__main__":
    main()