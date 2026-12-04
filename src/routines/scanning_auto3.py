"""
Automated Scanning Routine — Version 3.0 (Manual & CSV Batch Runner)
Integrates Thorlabs KDC101 stage(s) with the Spectrum AWG (M2p.6576) and
DAQ (M2p.5943-x4) in Multiple Recording mode.

Architecture (LIPA-IO Hierarchy):
  Batch (1 manual entry or N CSV rows)
    -> Measurement (1 MeasurementConfig -> 1 immutable v3.0 SI HDF5 file)
      -> Sequence (each (tx_pos, rx_pos) stage pair)
        -> Acquisition (N repeated laser-triggered A-scans, software-averaged)

Unit Convention (SI-by-default):
- Human-facing CSV files may use explicit lab-unit headers (_mm, _us, _MHz,
  _kHz, _mJ); `data_io.load_csv` converts all fields immediately to base SI.
- Inside this script and in all HDF5 v3.0 files, all physical quantities are
  strictly base SI (m, s, Hz, J, V, ohm). Hardware-specific unit conversions
  (Thorlabs Kinesis mm, spcm pint quantities) happen strictly at driver calls.
"""
# %%
import os
from pathlib import Path
import time
from typing import Any

import h5py
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert
import spcm
from spcm import units

from data_io.load_csv import HardwareDefaults, MeasurementConfig, load_measurement_csv
from instruments.m2p5943_daq import SpectrumDAQ
from instruments.m2p6576_awg import SpectrumAWG
from instruments.thorlabs_kdc101 import KDC101

# =============================================================================
# 1. RUN CONTROL (normally the ONLY section you need to edit)
# =============================================================================
RUN_MODE = "manual"       # Options: "manual" (parameters below) | "csv" (batch plan)
PLOT_MODE = "live"        # Options: "live" (b-scan step by step) | "full" (final only) | "none"
CSV_CONFIG_PATH = Path(__file__).resolve().parent / "measurement_plan_template.csv"
WAIT_FOR_ENTER = False    # True: pause for Enter after hardware connect before scanning

# =============================================================================
# 2. MANUAL MEASUREMENT PARAMETERS (used when RUN_MODE == "manual", here everything in SI)
# =============================================================================
SAMPLE_MATERIAL = "Aluminum"
LASER_WAVEFORM = 19
LASER_PRF = 10000.0                                 # Hz (10 kHz)
LASER_ENERGY = 0.28e-3                              # J (0.28 mJ)

RX_POSITIONS = np.arange(6e-3, 12.0e-3, 0.2e-3)     # m (interferometer stage)
TX_POSITIONS = np.array([0.0])                      # m (pulsed laser stage; stationary if 1 point)

PRE_TRIGGER_DURATION = 2e-6                         # s
POST_TRIGGER_DURATION = 58e-6                       # s
DAQ_SAMPLE_RATE = 80e6                              # Hz
NUMBER_OF_ASCANS = 24576                            # repeated acquisitions per sequence
AVERAGING_BLOCK_SIZE = 2048                         # software averaging block size

TRAIN_PATTERN = [1]                                 # 1 = pulse, 0 = empty slot
TRAIN_PERIOD = 10e-6                                # s (slot length)

SAVE_DATA = True
SAVE_FORMATS = ("semi_raw", "avg")                  # subset of ('raw', 'semi_raw', 'avg')
FILE_PREFIX = "data_spm"
FILE_POSTFIX = ""
SAVE_DIR = r"C:\LIPA_Project\LIPA_Data"

# =============================================================================
# 3. FIXED HARDWARE DEFAULTS 
# =============================================================================
HARDWARE_DEFAULTS = HardwareDefaults(
    awg_device="/dev/spcm0",
    daq_device="/dev/spcm1",
    rx_stage_serial="27266437",
    tx_stage_serial=None,             # Set serial string once 2nd linear stage is added
    max_stage_travel=12.0e-3,         # m (Z812B travel limit)
    settling_time=0.1,                # s
    awg_sample_rate=125e6,            # Hz
    awg_waveform_duration=100e-6,     # s (auto-extended if record/train exceeds this)
    awg_output_load=50.0,             # ohm
    awg_ch1_amp=5.0 * 0.5,            # V (factor 0.5 accounts for high-Z DAQ input)
    trigger_pulse_width=1e-6,         # s
    trigger_pulse_level_fraction=1.0,
    awg_ch2_amp=5.0 * 0.5,            # V
    train_level_fraction=1.0,
    train_pulse_width=0.5e-6,         # s
    train_delay=0.0,                  # s
    daq_ch1_range=10.0,               # V (trigger pulse)
    daq_ch2_range=0.2,                # V (interferometer signal)
    daq_ch3_range=10.0,               # V (pulse train monitor)
    daq_ch4_range=10.0,               # V (enabled to satisfy 4-channel power-of-2 rule)
    daq_offset=0.0,                   # V
    daq_timeout=5.0,                  # s
    trigger_level_fraction=0.5,
    laser_period_margin=1e-6,         # s
    sample_material=SAMPLE_MATERIAL,
    laser_waveform=LASER_WAVEFORM,
    laser_prf=LASER_PRF,
    laser_energy=LASER_ENERGY,
    save_data=SAVE_DATA,
    save_formats=SAVE_FORMATS,
    file_prefix=FILE_PREFIX,
    save_dir=SAVE_DIR,
)

# Card channel mapping constants
DAQ_TERMINATION_HIGH_IMP = 0          # 0 = 1 Mohm (high impedance)
DAQ_TERMINATION_LOW_IMP = 1           # 1 = 50 ohm (low impedance)
DAQ_TRIGGER_CH = 0
DAQ_SIGNAL_IDX = 1                    # Index in DAQ_USED_CHANNELS for CH2 signal
DAQ_USED_CHANNELS = [0, 1, 2]
DAQ_CH_TERMS = [
    DAQ_TERMINATION_HIGH_IMP,
    DAQ_TERMINATION_LOW_IMP,
    DAQ_TERMINATION_HIGH_IMP,
    DAQ_TERMINATION_HIGH_IMP,
]
TRIGGER_MODE = spcm.SPC_TM_POS        # Rising edge

# %%
# =============================================================================
# 4. HELPER FUNCTIONS
# =============================================================================
def to_samples(duration_s: float, rate_hz: float) -> int:
    return int(round(rate_hz * duration_s))


def build_manual_measurement(hw: HardwareDefaults) -> MeasurementConfig:
    """Create a validated single MeasurementConfig from Section 2 manual parameters."""
    record_dur = PRE_TRIGGER_DURATION + POST_TRIGGER_DURATION
    last_active = [k for k, bit in enumerate(TRAIN_PATTERN) if bit]
    train_end = (
        hw.train_delay + last_active[-1] * TRAIN_PERIOD + hw.train_pulse_width
        if last_active
        else 0.0
    )
    awg_waveform_dur = max(
        hw.awg_waveform_duration,
        record_dur + hw.laser_period_margin,
        train_end + hw.laser_period_margin,
    )

    meas = MeasurementConfig(
        measurement_id=1,
        rx_positions=np.asarray(RX_POSITIONS, dtype=float),
        tx_positions=np.asarray(TX_POSITIONS, dtype=float),
        pre_trigger_duration=float(PRE_TRIGGER_DURATION),
        post_trigger_duration=float(POST_TRIGGER_DURATION),
        daq_sample_rate=float(DAQ_SAMPLE_RATE),
        number_of_ascans=int(NUMBER_OF_ASCANS),
        averaging_block_size=int(AVERAGING_BLOCK_SIZE),
        train_pattern=list(TRAIN_PATTERN),
        train_period=float(TRAIN_PERIOD),
        train_delay=hw.train_delay,
        train_pulse_width=hw.train_pulse_width,
        awg_sample_rate=hw.awg_sample_rate,
        awg_waveform_duration=awg_waveform_dur,
        settling_time=hw.settling_time,
        sample_material=SAMPLE_MATERIAL,
        laser_waveform=int(LASER_WAVEFORM),
        laser_prf=float(LASER_PRF),
        laser_energy=float(LASER_ENERGY),
        save_data=bool(SAVE_DATA),
        save_formats=tuple(SAVE_FORMATS),
        file_prefix=FILE_PREFIX,
        file_postfix=FILE_POSTFIX,
        save_dir=SAVE_DIR,
    )
    meas.validate(hw)
    return meas


def load_measurements(
    run_mode: str,
    csv_path: Path | str,
    hw: HardwareDefaults,
) -> list[MeasurementConfig]:
    """Load and validate all measurements before touching any hardware."""
    mode = run_mode.strip().lower()
    if mode == "manual":
        return [build_manual_measurement(hw)]
    if mode == "csv":
        return load_measurement_csv(csv_path, defaults=hw)
    raise ValueError(f"Unsupported RUN_MODE={run_mode!r}. Choose 'manual' or 'csv'.")


def configure_hardware_for_measurement(
    awg: SpectrumAWG,
    daq: SpectrumDAQ,
    meas: MeasurementConfig,
    hw: HardwareDefaults,
) -> tuple[int, int, np.ndarray]:
    """Configure AWG waveform/loops and DAQ multi-recording buffers for one Measurement."""
    awg_rate_q = meas.awg_sample_rate * units.Hz
    daq_rate_q = meas.daq_sample_rate * units.Hz

    awg.configure_dual_channel(
        sample_rate=awg_rate_q,
        output_load=hw.awg_output_load * units.ohm,
        amp_ch1=hw.awg_ch1_amp * units.V,
        amp_ch2=hw.awg_ch2_amp * units.V,
        loops=meas.number_of_ascans,
    )

    awg.load_pulse_and_train(
        total_samples=to_samples(meas.awg_waveform_duration, meas.awg_sample_rate),
        trigger_samples=to_samples(hw.trigger_pulse_width, meas.awg_sample_rate),
        trigger_fraction=hw.trigger_pulse_level_fraction,
        train_pattern=meas.train_pattern,
        train_delay_samples=to_samples(meas.train_delay, meas.awg_sample_rate),
        train_period_samples=to_samples(meas.train_period, meas.awg_sample_rate),
        train_width_samples=to_samples(meas.train_pulse_width, meas.awg_sample_rate),
        train_fraction=hw.train_level_fraction,
    )

    daq_ch_ranges = [
        hw.daq_ch1_range * units.V,
        hw.daq_ch2_range * units.V,
        hw.daq_ch3_range * units.V,
        hw.daq_ch4_range * units.V,
    ]
    pulse_height_v = hw.trigger_pulse_level_fraction * hw.awg_ch1_amp
    trigger_level_q = (hw.trigger_level_fraction * pulse_height_v) * units.V
    timeout_q = (meas.number_of_ascans * meas.laser_period * 1.5 + hw.daq_timeout) * units.s

    daq.configure_multi_recording(
        sample_rate=daq_rate_q,
        num_segments=meas.number_of_ascans,
        timeout=timeout_q,
        ch_ranges=daq_ch_ranges,
        ch_terminations=DAQ_CH_TERMS,
        offset=hw.daq_offset * units.V,
        trigger_ch=DAQ_TRIGGER_CH,
        trigger_mode=TRIGGER_MODE,
        trigger_level=trigger_level_q,
    )

    segment_samples = to_samples(meas.record_duration, meas.daq_sample_rate)
    post_samples = to_samples(meas.post_trigger_duration, meas.daq_sample_rate)
    allocated_segment_samples = -(-segment_samples // 32) * 32

    daq.allocate_multi_buffer(
        num_segments=meas.number_of_ascans,
        segment_samples=segment_samples,
        post_samples=post_samples,
    )

    time_axis = (
        np.arange(allocated_segment_samples) - (allocated_segment_samples - post_samples)
    ) / meas.daq_sample_rate

    return allocated_segment_samples, post_samples, time_axis


def run_single_measurement(
    awg: SpectrumAWG,
    daq: SpectrumDAQ,
    stage_rx: KDC101,
    meas: MeasurementConfig,
    hw: HardwareDefaults,
    plot_mode: str,
    stage_tx: KDC101 | None = None,
) -> dict[str, Any]:
    """Execute all Sequences `(tx_pos, rx_pos)` in a single Measurement."""
    allocated_samples, _, time_axis = configure_hardware_for_measurement(awg, daq, meas, hw)

    sequences = meas.sequence_pairs()
    num_sequences = len(sequences)
    num_semi_raw = meas.num_semi_raw

    b_scan_avg = np.zeros((num_sequences, allocated_samples))
    semi_raw_dataset = (
        np.zeros((num_sequences, num_semi_raw, allocated_samples))
        if "semi_raw" in meas.save_formats
        else None
    )
    raw_dataset = (
        np.zeros((num_sequences, meas.number_of_ascans, allocated_samples), dtype=np.float32)
        if "raw" in meas.save_formats
        else None
    )

    # Setup live plotting if requested
    fig_live, cax, line_live = None, None, None
    rx_seq_positions = np.array([rx for _, rx in sequences], dtype=float)
    tx_seq_positions = np.array([tx for tx, _ in sequences], dtype=float)

    if plot_mode == "live":
        plt.ion()
        fig_live = plt.figure(1, figsize=(10, 6))
        fig_live.clf()
        ax = fig_live.add_subplot(111)
        if num_sequences == 1:
            (line_live,) = ax.plot(time_axis, b_scan_avg[0])
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Voltage (V)")
            ax.set_title(f"Live A-Scan — Measurement {meas.measurement_id}")
        else:
            x_min, x_max = rx_seq_positions.min(), rx_seq_positions.max()
            if x_min == x_max:
                x_min, x_max = x_min - 0.5e-3, x_max + 0.5e-3
            cax = ax.imshow(
                b_scan_avg.T,
                aspect="auto",
                cmap="viridis",
                interpolation="nearest",
                extent=[x_min, x_max, time_axis[-1], time_axis[0]],
            )
            ax.set_xlabel("Position (m)")
            ax.set_ylabel("Time (s)")
            ax.set_title(f"Live B-Scan — Measurement {meas.measurement_id}")
            fig_live.colorbar(cax, ax=ax, label="Voltage (V)")
        plt.show()

    print(
        f"\n[Measurement {meas.measurement_id}] Starting {num_sequences} sequence(s) "
        f"({meas.number_of_ascans} A-scans/seq)..."
    )
    start_time = time.time()
    completed = 0
    interrupted = False
    last_tx_pos: float | None = None

    try:
        for seq_idx, (tx_pos, rx_pos) in enumerate(sequences):
            # 1. Move & Stabilize (Thorlabs Kinesis KDC101 API expects millimeters)
            if stage_tx is not None and (last_tx_pos is None or tx_pos != last_tx_pos):
                stage_tx.move_abs(tx_pos * 1e3)
                last_tx_pos = tx_pos
            stage_rx.move_abs(rx_pos * 1e3)
            time.sleep(meas.settling_time)

            # 2. Acquire all repeated A-scans for this sequence
            daq.arm()
            awg.start()
            daq.wait_ready()

            # 3. Pull Data (Volts)
            time_data_array = daq.read_all_data(
                used_channels=DAQ_USED_CHANNELS,
                num_segments=meas.number_of_ascans,
                segment_samples=allocated_samples,
            )

            # 4. Software Averaging
            signal_ascans = time_data_array[DAQ_SIGNAL_IDX]

            if raw_dataset is not None:
                raw_dataset[seq_idx, :, :] = signal_ascans

            if semi_raw_dataset is not None:
                semi_raw_ascans = signal_ascans.reshape(
                    num_semi_raw, meas.averaging_block_size, allocated_samples
                ).mean(axis=1)
                semi_raw_dataset[seq_idx, :, :] = semi_raw_ascans
                a_scan_avg = semi_raw_ascans.mean(axis=0)
            else:
                a_scan_avg = signal_ascans.mean(axis=0)

            b_scan_avg[seq_idx, :] = a_scan_avg
            completed += 1

            # 5. Live Plot Update
            if plot_mode == "live" and fig_live is not None:
                if line_live is not None:
                    line_live.set_ydata(a_scan_avg)
                    ax = fig_live.axes[0]
                    ax.relim()
                    ax.autoscale_view()
                elif cax is not None:
                    cax.set_data(b_scan_avg.T)
                    c_min = b_scan_avg[:completed, :].min()
                    c_max = b_scan_avg[:completed, :].max()
                    if c_min != c_max:
                        cax.set_clim(vmin=c_min, vmax=c_max)
                fig_live.canvas.draw()
                fig_live.canvas.flush_events()

    except KeyboardInterrupt:
        interrupted = True
        print("\nMeasurement interrupted by user! Preserving captured sequences...")

    elapsed = time.time() - start_time
    print(f"[Measurement {meas.measurement_id}] Completed {completed}/{num_sequences} sequences in {elapsed:.2f} s.")
    if completed > 0:
        print(f"Average time per sequence: {elapsed / completed:.3f} s")

    return {
        "completed": completed,
        "interrupted": interrupted,
        "elapsed": elapsed,
        "time_axis": time_axis,
        "rx_positions": rx_seq_positions[:completed],
        "tx_positions": tx_seq_positions[:completed],
        "avg": b_scan_avg[:completed],
        "semi_raw": semi_raw_dataset[:completed] if semi_raw_dataset is not None else None,
        "raw": raw_dataset[:completed] if raw_dataset is not None else None,
    }


def save_lipa_v3_h5(meas: MeasurementConfig, result: dict[str, Any]) -> Path:
    """Write one immutable LIPA-IO v3.0 SI HDF5 file for a completed Measurement."""
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    suffix = f"_{meas.file_postfix}" if meas.file_postfix else ""
    filename = f"{meas.file_prefix}_{timestamp}{suffix}.h5"
    filepath = Path(meas.save_dir) / filename
    filepath.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving immutable raw data to {filepath}...")

    with h5py.File(str(filepath), "w") as h5f:
        # 1. MTD: Global Metadata (all scalar physical quantities in base SI)
        mtd = h5f.create_group("MTD")
        mtd.attrs["version"] = "3.0"
        mtd.attrs["units_standard"] = "SI"
        mtd.attrs["measurement_id"] = str(meas.measurement_id)
        mtd.attrs["operator"] = os.getlogin()
        mtd.attrs["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
        mtd.attrs["sample_material"] = meas.sample_material
        mtd.attrs["laser_waveform"] = meas.laser_waveform
        mtd.attrs["laser_prf"] = float(meas.laser_prf)                     # Hz
        mtd.attrs["laser_energy"] = float(meas.laser_energy)               # J
        mtd.attrs["awg_sample_rate"] = float(meas.awg_sample_rate)         # Hz
        mtd.attrs["daq_sample_rate"] = float(meas.daq_sample_rate)         # Hz
        mtd.attrs["pre_trigger_duration"] = float(meas.pre_trigger_duration)   # s
        mtd.attrs["post_trigger_duration"] = float(meas.post_trigger_duration) # s
        mtd.attrs["record_duration"] = float(meas.record_duration)         # s
        mtd.attrs["awg_waveform_duration"] = float(meas.awg_waveform_duration) # s
        mtd.attrs["train_pattern"] = np.asarray(meas.train_pattern, dtype=np.int8)
        mtd.attrs["train_period"] = float(meas.train_period)               # s
        mtd.attrs["number_of_ascans"] = int(meas.number_of_ascans)
        mtd.attrs["number_of_positions"] = int(result["completed"])
        mtd.attrs["averages_per_position"] = int(meas.number_of_ascans)
        mtd.attrs["semi_raw_blocks"] = int(meas.num_semi_raw)
        mtd.attrs["averaging_block_size"] = int(meas.averaging_block_size)
        mtd.attrs["total_measurement_time"] = float(result["elapsed"])     # s

        # 2. SPM: Sequence Parameter Matrix
        spm = h5f.create_group("SPM")
        rx_ds = spm.create_dataset("scan_positions", data=result["rx_positions"])
        rx_ds.attrs["units"] = "m"

        tx_ds = spm.create_dataset("tx_positions", data=result["tx_positions"])
        tx_ds.attrs["units"] = "m"

        time_ds = spm.create_dataset("time_axis", data=result["time_axis"])
        time_ds.attrs["units"] = "s"

        # 3. DC: Data Cubes
        dc = h5f.create_group("DC")
        if "raw" in meas.save_formats and result["raw"] is not None:
            raw_ds = dc.create_dataset("a_scan_raw", data=result["raw"])
            raw_ds.attrs["units"] = "V"
        if "semi_raw" in meas.save_formats and result["semi_raw"] is not None:
            semi_ds = dc.create_dataset("a_scan_semi_raw", data=result["semi_raw"])
            semi_ds.attrs["units"] = "V"
        if "avg" in meas.save_formats:
            avg_ds = dc.create_dataset("a_scan_avg", data=result["avg"])
            avg_ds.attrs["units"] = "V"

    print("Data saving complete.")
    return filepath


def plot_final_bscan(
    positions: np.ndarray,
    time_axis: np.ndarray,
    b_scan_avg: np.ndarray,
    daq_sample_rate: float,
    title_prefix: str = "",
    fig_num: int = 2,
) -> None:
    """Display bandpass-filtered and Hilbert-envelope final plots (SI units)."""
    nt = b_scan_avg.shape[1]
    freqs_complex = np.fft.fftfreq(nt, d=1.0 / daq_sample_rate)
    f_low = 1.5e6
    f_high = 10.0e6
    order = 4
    H_low = 1 / np.sqrt(1 + (f_low / np.maximum(np.abs(freqs_complex), 1e-30)) ** (4 * order))
    H_high = 1 / np.sqrt(1 + (np.abs(freqs_complex) / f_high) ** (4 * order))
    H_total = H_low * H_high

    spectrum_filtered = np.fft.fft(b_scan_avg, axis=1) * H_total[np.newaxis, :]
    b_scan_filtered = np.real(np.fft.ifft(spectrum_filtered, axis=1))
    b_scan_envelope = np.abs(hilbert(b_scan_filtered, axis=1))

    fig = plt.figure(fig_num, figsize=(12, 6))
    fig.clf()
    ax1 = fig.add_subplot(121)
    ax2 = fig.add_subplot(122)

    if b_scan_avg.shape[0] == 1:
        ax1.plot(time_axis, b_scan_filtered[0])
        ax1.set_title(f"{title_prefix}Filtered A-Scan")
        ax1.set_xlabel("Time (s)")
        ax1.set_ylabel("Voltage (V)")
        ax1.grid(True)

        ax2.plot(time_axis, b_scan_envelope[0])
        ax2.set_title(f"{title_prefix}Envelope of Filtered A-Scan")
        ax2.set_xlabel("Time (s)")
        ax2.set_ylabel("Voltage (V)")
        ax2.grid(True)
    else:
        diffs = np.diff(np.sort(np.unique(positions)))
        dx = float(np.min(diffs)) if diffs.size > 0 else 1e-3
        x_regular = np.arange(positions.min(), positions.max() + dx, dx)
        idx_grid = np.round((positions - positions.min()) / dx).astype(int)
        idx_grid = np.clip(idx_grid, 0, len(x_regular) - 1)

        filt_grid = np.full((nt, len(x_regular)), np.nan)
        filt_grid[:, idx_grid] = b_scan_filtered.T

        env_grid = np.full((nt, len(x_regular)), np.nan)
        env_grid[:, idx_grid] = b_scan_envelope.T

        extent = (x_regular.min() - dx / 2, x_regular.max() + dx / 2, time_axis[-1], time_axis[0])

        im1 = ax1.imshow(
            filt_grid,
            extent=extent,
            cmap="viridis",
            aspect="auto",
            interpolation="nearest",
            vmin=-0.002,
            vmax=0.002,
        )
        fig.colorbar(im1, ax=ax1, label="Voltage (V)")
        ax1.set_title(f"{title_prefix}Filtered")
        ax1.set_xlabel("Position (m)")
        ax1.set_ylabel("Time (s)")
        ax1.ticklabel_format(axis="y", style="sci", scilimits=(-6, -6))

        im2 = ax2.imshow(
            env_grid,
            extent=extent,
            cmap="viridis",
            aspect="auto",
            interpolation="nearest",
            vmin=0.0,
            vmax=0.002,
        )
        fig.colorbar(im2, ax=ax2, label="Voltage (V)")
        ax2.set_title(f"{title_prefix}Envelope of Filtered")
        ax2.set_xlabel("Position (m)")
        ax2.set_ylabel("Time (s)")
        ax2.ticklabel_format(axis="y", style="sci", scilimits=(-6, -6))

    fig.tight_layout()
    fig.canvas.draw()
    fig.canvas.flush_events()


def main():
    plot_mode = PLOT_MODE.strip().lower()
    if plot_mode not in ("live", "full", "none"):
        raise ValueError(f"Unsupported PLOT_MODE={PLOT_MODE!r}. Choose 'live', 'full', or 'none'.")

    # 1. Load and validate EVERY measurement BEFORE connecting any hardware
    measurements = load_measurements(RUN_MODE, CSV_CONFIG_PATH, HARDWARE_DEFAULTS)
    print(f"Loaded and validated {len(measurements)} measurement(s) in '{RUN_MODE}' mode.")

    awg: SpectrumAWG | None = None
    daq: SpectrumDAQ | None = None
    stage_rx: KDC101 | None = None
    stage_tx: KDC101 | None = None
    any_plots_created = False

    try:
        # 2. Connect hardware ONCE for the entire batch
        print("Connecting to hardware...")
        stage_rx = KDC101(serial_no=HARDWARE_DEFAULTS.rx_stage_serial)
        stage_rx.connect()
        stage_rx.home()

        if HARDWARE_DEFAULTS.tx_stage_serial is not None:
            stage_tx = KDC101(serial_no=HARDWARE_DEFAULTS.tx_stage_serial)
            stage_tx.connect()
            stage_tx.home()

        awg = SpectrumAWG(HARDWARE_DEFAULTS.awg_device)
        daq = SpectrumDAQ(HARDWARE_DEFAULTS.daq_device)

        if WAIT_FOR_ENTER:
            input("Hardware connected. Press Enter to begin measurement batch...")

        # 3. Outer Loop: Measurement -> Sequence -> Acquisition
        for m_idx, meas in enumerate(measurements, start=1):
            print(f"\n=== Running Measurement {m_idx}/{len(measurements)} (ID: {meas.measurement_id}) ===")
            result = run_single_measurement(
                awg=awg,
                daq=daq,
                stage_rx=stage_rx,
                meas=meas,
                hw=HARDWARE_DEFAULTS,
                plot_mode=plot_mode,
                stage_tx=stage_tx,
            )

            if result["completed"] == 0:
                print(f"No data collected for Measurement {meas.measurement_id}.")
            else:
                if meas.save_data:
                    save_lipa_v3_h5(meas, result)

                if plot_mode in ("live", "full"):
                    plot_final_bscan(
                        positions=result["rx_positions"],
                        time_axis=result["time_axis"],
                        b_scan_avg=result["avg"],
                        daq_sample_rate=meas.daq_sample_rate,
                        title_prefix=f"Meas {meas.measurement_id} — ",
                        fig_num=2 if len(measurements) > 1 else 2,
                    )
                    any_plots_created = True

            if result["interrupted"]:
                print("Stopping remaining batch measurements after user interrupt.")
                break

        print("\nBatch complete. Homing stage(s)...")
        stage_rx.home()
        if stage_tx is not None:
            stage_tx.home()

    except Exception as e:
        print(f"An error occurred during the measurement batch: {e}")
        raise

    finally:
        print("Releasing hardware...")
        if stage_rx:
            try:
                stage_rx.disconnect()
            except Exception:
                pass
        if stage_tx:
            try:
                stage_tx.disconnect()
            except Exception:
                pass
        if awg:
            try:
                awg.close()
            except Exception:
                pass
        if daq:
            try:
                daq.close()
            except Exception:
                pass

    if any_plots_created and plot_mode != "none":
        plt.ioff()
        plt.show()


if __name__ == "__main__":
    main()

# %%
