"""
Automated Scanning Routine — Version 3

Unit Convention (SI-by-default):
- All physical quantities in code, metadata, and HDF5 datasets are in base SI
  units: meters (m), seconds (s), Hertz (Hz), Joules (J), Volts (V), Ohms (ohm).
- Variable and HDF5 dataset names omit redundant unit suffixes; every HDF5
  dataset carries an explicit `units` attribute (and `MTD` sets
  `units_standard = "SI"`) so files remain self-describing.
- Hardware API unit conversions (e.g., Thorlabs Kinesis expecting mm) happen
  explicitly at the driver call boundary.
- Raw measurement HDF5 files are immutable: derived coordinates (CSPM) are
  written to a separate file by `data_io/cpsm_conversion.py`, never appended
  to the raw data file.
"""
# %%
import os
import time
import numpy as np
import spcm
from spcm import units
import matplotlib.pyplot as plt
from scipy.signal import hilbert
import h5py

from instruments.thorlabs_kdc101 import KDC101
from instruments.m2p6576_awg import SpectrumAWG
from instruments.m2p5943_daq import SpectrumDAQ

# =============================================================================
# 1. MEASUREMENT PARAMETERS (all physical values in base SI units)
# =============================================================================
# --- Data Saving -------------------------------------------------------------
SAVE_DATA = True
# Options: 'raw', 'semi_raw', 'avg'. The script allocates and saves ONLY what is listed.
SAVE_FORMATS = ['semi_raw', 'avg']
FILE_PREFIX = "data_spm"
SAVE_DIR = r"C:\LIPA_Project\LIPA_Data"  # Directory to save immutable raw HDF5 files.

# --- Laser & Sample Metadata (MTD) -------------------------------------------
LASER_WAVEFORM = 19
LASER_PRF = 10000.0                      # Hz (10 kHz)
LASER_ENERGY = 0.28e-3                   # J (0.28 mJ)
SAMPLE_MATERIAL = "Aluminum"

# --- Cards & Stage -----------------------------------------------------------
AWG_DEVICE = '/dev/spcm0'                # Spectrum AWG (trigger pulse & pulse train)
DAQ_DEVICE = '/dev/spcm1'                # Spectrum DAQ (digitizer)
STAGE_SERIAL = "27266437"                # Thorlabs KDC101 serial number

# --- Scanning ----------------------------------------------------------------
SCAN_POSITIONS = np.arange(6e-3, 12.0e-3, 0.2e-3)  # m (6 mm to 12 mm, step 0.2 mm)
SETTLING_TIME = 0.1                      # s (wait after stage motion before acquisition)

# --- AWG General -------------------------------------------------------------
AWG_WAVEFORM_DURATION = 100e-6 * units.s # s (must exceed full pulse train; rest is 0 V)
AWG_SAMPLE_RATE = 125e6 * units.Hz       # Hz (driver picks closest valid rate)
AWG_OUTPUT_LOAD = 50.0 * units.ohm       # ohm (matched to 50 ohm or units.highZ)

# --- AWG CH1: trigger pulse (goes to DAQ CH1) --------------------------------
AWG_CH1_AMP = 5.0 * units.V * 0.5        # V (factor 0.5 accounts for high-Z DAQ input)
TRIGGER_PULSE_WIDTH = 1e-6 * units.s     # s
TRIGGER_PULSE_LEVEL_FRACTION = 1.0       # fraction of AWG_CH1_AMP (0 < x <= 1)

# --- AWG CH2: pulse train (triggers laser & monitored on DAQ CH3) ------------
AWG_CH2_AMP = 5.0 * units.V * 0.5        # V (factor 0.5 accounts for high-Z DAQ input)
TRAIN_LEVEL_FRACTION = 1.0               # fraction of AWG_CH2_AMP (0 < x <= 1)
TRAIN_PATTERN = [1]                      # 1 = pulse, 0 = empty slot of length TRAIN_PERIOD
TRAIN_PULSE_WIDTH = 0.5e-6 * units.s     # s
TRAIN_PERIOD = 10e-6 * units.s           # s (must be > TRAIN_PULSE_WIDTH)
TRAIN_DELAY = 0.0 * units.s              # s (from trigger edge t = 0 to first slot)

# --- DAQ Input Channels ------------------------------------------------------
DAQ_TERMINATION_HIGH_IMP = 0             # 1 = 50 ohm, 0 = 1 Mohm (high impedance)
DAQ_TERMINATION_LOW_IMP = 1              # 1 = 50 ohm, 0 = 1 Mohm (low impedance)
DAQ_CH1_RANGE = 10.0 * units.V           # V (+/- range for trigger pulse on CH1)
DAQ_CH2_RANGE = 0.2 * units.V            # V (+/- range for interferometer signal on CH2)
DAQ_CH3_RANGE = 10.0 * units.V           # V (+/- range for pulse train monitor on CH3)
DAQ_OFFSET = 0.0 * units.V               # V (input offset for all channels)

# --- DAQ Clock & Recording Window --------------------------------------------
DAQ_SAMPLE_RATE = 80e6 * units.Hz        # Hz (with 4 channels enabled)
RECORD_DURATION = 60e-6 * units.s        # s (total recording length per A-scan)
POST_TRIGGER_DURATION = 58e-6 * units.s  # s (recording duration after trigger t > 0)
DAQ_TIMEOUT = 5.0 * units.s              # s (safety margin added to acquisition timeout)
AVERAGING_BLOCK_SIZE = 2048              # power-of-2 block size for software averaging
NUMBER_OF_ASCANS = 24576                 # total triggered A-scans per position (12 x 2048)
LASER_PERIOD = RECORD_DURATION + 1e-6 * units.s  # s (must be >= RECORD_DURATION)

# --- DAQ Trigger (on DAQ CH1) ------------------------------------------------
TRIGGER_LEVEL_FRACTION = 0.5             # fraction of trigger pulse height
TRIGGER_MODE = spcm.SPC_TM_POS           # rising edge

# --- Script Behaviour --------------------------------------------------------
WAIT_FOR_ENTER = False                   # True: pause for Enter before starting scan

# =============================================================================
# DERIVED VALUES
# =============================================================================
DAQ_TRIGGER_CH = 0
DAQ_SIGNAL_IDX = 1  # Index in DAQ_USED_CHANNELS corresponding to the signal (CH2)
DAQ_USED_CHANNELS = [0, 1, 2]

# Channel configurations mapped to card expectations (4 channels must be enabled)
DAQ_CH_RANGES = [DAQ_CH1_RANGE, DAQ_CH2_RANGE, DAQ_CH3_RANGE, 10.0 * units.V]
DAQ_CH_TERMS = [
    DAQ_TERMINATION_HIGH_IMP,
    DAQ_TERMINATION_LOW_IMP,
    DAQ_TERMINATION_HIGH_IMP,
    DAQ_TERMINATION_HIGH_IMP,
]

# Absolute trigger level in Volts (SI)
pulse_height = TRIGGER_PULSE_LEVEL_FRACTION * AWG_CH1_AMP
TRIGGER_LEVEL = (TRIGGER_LEVEL_FRACTION * pulse_height).to(units.V)

# %%
# =============================================================================
# 2. HELPER FUNCTIONS
# =============================================================================
def to_samples(duration, rate):
    return int(round(rate.to(units.Hz).magnitude * duration.to(units.s).magnitude))


def main():
    awg, daq, stage = None, None, None

    try:
        print("Connecting to hardware...")
        stage = KDC101(serial_no=STAGE_SERIAL)
        stage.connect()

        awg = SpectrumAWG(AWG_DEVICE)
        daq = SpectrumDAQ(DAQ_DEVICE)

        # ---------------------------------------------------------------------
        # HARDWARE CONFIGURATION
        # ---------------------------------------------------------------------
        print("Configuring AWG...")
        awg.configure_dual_channel(
            sample_rate=AWG_SAMPLE_RATE,
            output_load=AWG_OUTPUT_LOAD,
            amp_ch1=AWG_CH1_AMP,
            amp_ch2=AWG_CH2_AMP,
            loops=NUMBER_OF_ASCANS,
        )

        awg.load_pulse_and_train(
            total_samples=to_samples(AWG_WAVEFORM_DURATION, AWG_SAMPLE_RATE),
            trigger_samples=to_samples(TRIGGER_PULSE_WIDTH, AWG_SAMPLE_RATE),
            trigger_fraction=TRIGGER_PULSE_LEVEL_FRACTION,
            train_pattern=TRAIN_PATTERN,
            train_delay_samples=to_samples(TRAIN_DELAY, AWG_SAMPLE_RATE),
            train_period_samples=to_samples(TRAIN_PERIOD, AWG_SAMPLE_RATE),
            train_width_samples=to_samples(TRAIN_PULSE_WIDTH, AWG_SAMPLE_RATE),
            train_fraction=TRAIN_LEVEL_FRACTION,
        )

        print("Configuring DAQ...")
        acquisition_timeout = (NUMBER_OF_ASCANS * LASER_PERIOD * 1.5 + DAQ_TIMEOUT).to(units.s)

        daq.configure_multi_recording(
            sample_rate=DAQ_SAMPLE_RATE,
            num_segments=NUMBER_OF_ASCANS,
            timeout=acquisition_timeout,
            ch_ranges=DAQ_CH_RANGES,
            ch_terminations=DAQ_CH_TERMS,
            offset=DAQ_OFFSET,
            trigger_ch=DAQ_TRIGGER_CH,
            trigger_mode=TRIGGER_MODE,
            trigger_level=TRIGGER_LEVEL,
        )

        segment_samples = to_samples(RECORD_DURATION, DAQ_SAMPLE_RATE)
        post_samples = to_samples(POST_TRIGGER_DURATION, DAQ_SAMPLE_RATE)

        # Exact samples allocated in card memory (multiples of 32)
        allocated_segment_samples = -(-segment_samples // 32) * 32

        daq.allocate_multi_buffer(
            num_segments=NUMBER_OF_ASCANS,
            segment_samples=segment_samples,
            post_samples=post_samples,
        )

        stage.home()

        if WAIT_FOR_ENTER:
            input("DAQ & AWG configured. Press Enter to start the scanning sequence...")

        # ---------------------------------------------------------------------
        # PREPARE PLOTTING & DATA STRUCTURES (SI: m, s, Hz, V)
        # ---------------------------------------------------------------------
        awg_sample_rate = float(AWG_SAMPLE_RATE.to(units.Hz).magnitude)
        daq_sample_rate = float(DAQ_SAMPLE_RATE.to(units.Hz).magnitude)
        time_axis = (
            np.arange(allocated_segment_samples) - (allocated_segment_samples - post_samples)
        ) / daq_sample_rate

        num_positions = len(SCAN_POSITIONS)
        num_semi_raw = NUMBER_OF_ASCANS // AVERAGING_BLOCK_SIZE

        b_scan_image = np.zeros((num_positions, allocated_segment_samples))

        if 'semi_raw' in SAVE_FORMATS:
            semi_raw_dataset = np.zeros((num_positions, num_semi_raw, allocated_segment_samples))
        if 'raw' in SAVE_FORMATS:
            raw_dataset = np.zeros(
                (num_positions, NUMBER_OF_ASCANS, allocated_segment_samples),
                dtype=np.float32,
            )

        # Setup Interactive Plotting
        plt.ion()
        fig, ax = plt.subplots(figsize=(10, 6))
        cax = ax.imshow(
            b_scan_image.T,
            aspect='auto',
            cmap='viridis',
            interpolation='nearest',
            extent=[SCAN_POSITIONS[0], SCAN_POSITIONS[-1], time_axis[-1], time_axis[0]],
        )
        ax.set_xlabel("Position (m)")
        ax.set_ylabel("Time (s)")
        ax.set_title("FMC B-Scan")
        fig.colorbar(cax, ax=ax, label="Voltage (V)")
        plt.show()

        # ---------------------------------------------------------------------
        # SCANNING LOOP
        # ---------------------------------------------------------------------
        print(f"\nStarting sequence over {num_positions} positions...")
        start_time = time.time()
        completed_positions = 0

        try:
            for idx, pos in enumerate(SCAN_POSITIONS):
                # 1. Move & Stabilize (Thorlabs Kinesis KDC101 API expects millimeters)
                stage.move_abs(pos * 1e3)
                time.sleep(SETTLING_TIME)

                # 2. Acquire
                daq.arm()
                awg.start()
                daq.wait_ready()

                # 3. Pull Data (Volts)
                time_data_array = daq.read_all_data(
                    used_channels=DAQ_USED_CHANNELS,
                    num_segments=NUMBER_OF_ASCANS,
                    segment_samples=allocated_segment_samples,
                )

                # 4. Software Averaging (Compression)
                signal_ascans = time_data_array[DAQ_SIGNAL_IDX]

                if 'raw' in SAVE_FORMATS:
                    raw_dataset[idx, :, :] = signal_ascans

                if 'semi_raw' in SAVE_FORMATS:
                    semi_raw_ascans = signal_ascans.reshape(
                        num_semi_raw, AVERAGING_BLOCK_SIZE, allocated_segment_samples
                    ).mean(axis=1)
                    semi_raw_dataset[idx, :, :] = semi_raw_ascans
                    a_scan_avg = semi_raw_ascans.mean(axis=0)
                else:
                    a_scan_avg = signal_ascans.mean(axis=0)

                # 5. Update Live B-Scan
                b_scan_image[idx, :] = a_scan_avg

                cax.set_data(b_scan_image.T)
                current_min = b_scan_image[:idx + 1, :].min()
                current_max = b_scan_image[:idx + 1, :].max()
                if current_min != current_max:
                    cax.set_clim(vmin=current_min, vmax=current_max)

                fig.canvas.draw()
                fig.canvas.flush_events()
                completed_positions += 1

        except KeyboardInterrupt:
            print("\nMeasurement interrupted by user! Halting sequence and preserving captured data.")

        total_measurement_time = time.time() - start_time
        print("\nSequence complete. Returning to home...")
        stage.home()
        plt.ioff()
        plt.show()

        if completed_positions == 0:
            print("No data collected. Exiting.")
            return

        # ---------------------------------------------------------------------
        # LIPA-IO v3.0 IMMUTABLE RAW DATA SAVING (SI units)
        # ---------------------------------------------------------------------
        if SAVE_DATA:
            filename = f"{FILE_PREFIX}_{time.strftime('%Y%m%d_%H%M%S')}.h5"
            filepath = os.path.join(SAVE_DIR, filename)
            print(f"\nSaving immutable raw data to {filepath}...")

            with h5py.File(filepath, 'w') as h5f:
                # 1. MTD: Global Metadata (all scalar physical quantities in base SI)
                mtd = h5f.create_group("MTD")
                mtd.attrs["version"] = "3.0"
                mtd.attrs["units_standard"] = "SI"
                mtd.attrs["operator"] = os.getlogin()
                mtd.attrs["date"] = time.strftime("%Y-%m-%d %H:%M:%S")
                mtd.attrs["sample_material"] = SAMPLE_MATERIAL
                mtd.attrs["laser_waveform"] = LASER_WAVEFORM
                mtd.attrs["laser_prf"] = float(LASER_PRF)                # Hz
                mtd.attrs["laser_energy"] = float(LASER_ENERGY)          # J
                mtd.attrs["awg_sample_rate"] = awg_sample_rate           # Hz
                mtd.attrs["daq_sample_rate"] = daq_sample_rate           # Hz
                mtd.attrs["number_of_ascans"] = NUMBER_OF_ASCANS
                mtd.attrs["number_of_positions"] = completed_positions
                mtd.attrs["averages_per_position"] = NUMBER_OF_ASCANS
                mtd.attrs["semi_raw_blocks"] = num_semi_raw
                mtd.attrs["averaging_block_size"] = AVERAGING_BLOCK_SIZE

                # 2. SPM: Sequence Parameter Matrix
                spm = h5f.create_group("SPM")
                pos_ds = spm.create_dataset(
                    "scan_positions", data=SCAN_POSITIONS[:completed_positions]
                )
                pos_ds.attrs["units"] = "m"

                time_ds = spm.create_dataset("time_axis", data=time_axis)
                time_ds.attrs["units"] = "s"

                # 3. DC: Data Cubes
                dc = h5f.create_group("DC")
                if 'raw' in SAVE_FORMATS:
                    raw_ds = dc.create_dataset(
                        "a_scan_raw", data=raw_dataset[:completed_positions]
                    )
                    raw_ds.attrs["units"] = "V"
                if 'semi_raw' in SAVE_FORMATS:
                    semi_ds = dc.create_dataset(
                        "a_scan_semi_raw", data=semi_raw_dataset[:completed_positions]
                    )
                    semi_ds.attrs["units"] = "V"
                if 'avg' in SAVE_FORMATS:
                    avg_ds = dc.create_dataset(
                        "a_scan_avg", data=b_scan_image[:completed_positions]
                    )
                    avg_ds.attrs["units"] = "V"

            print("Data saving complete.")

        # ---------------------------------------------------------------------
        # POST-PROCESSING: FILTERING & ENVELOPE
        # ---------------------------------------------------------------------
        print("\nApplying digital filter and computing Hilbert envelope...")
        b_scan_time = b_scan_image[:completed_positions]
        nt = b_scan_time.shape[1]

        freqs_complex = np.fft.fftfreq(nt, d=1.0 / daq_sample_rate)
        f_low = 1.5e6
        f_high = 10.0e6
        order = 4
        H_low = 1 / np.sqrt(1 + (f_low / np.maximum(np.abs(freqs_complex), 1e-30)) ** (4 * order))
        H_high = 1 / np.sqrt(1 + (np.abs(freqs_complex) / f_high) ** (4 * order))
        H_total = H_low * H_high

        b_scan_time_filtered = np.zeros_like(b_scan_time)
        b_scan_time_envelope = np.zeros_like(b_scan_time)

        for i in range(completed_positions):
            spectrum_complex = np.fft.fft(b_scan_time[i, :])
            spectrum_filtered = spectrum_complex * H_total
            a_scan_filt = np.real(np.fft.ifft(spectrum_filtered))
            b_scan_time_filtered[i, :] = a_scan_filt
            b_scan_time_envelope[i, :] = np.abs(hilbert(a_scan_filt))

        # ---------------------------------------------------------------------
        # FINAL PLOTTING
        # ---------------------------------------------------------------------
        fig2 = plt.figure(2, figsize=(12, 6))
        fig2.clf()
        ax1 = fig2.add_subplot(121)
        ax2 = fig2.add_subplot(122)

        x_values = SCAN_POSITIONS[:completed_positions]
        dx = np.min(np.diff(x_values)) if len(x_values) > 1 else 1e-3
        x_regular = np.arange(x_values.min(), x_values.max() + dx, dx)
        idx_grid = np.round((x_values - x_values.min()) / dx).astype(int)

        # Subplot 1: Filtered
        b_scan_time_filtered_T = b_scan_time_filtered[:, :nt].T
        b_scan_time_filtered_2 = np.full(
            (b_scan_time_filtered_T.shape[0], len(x_regular)), np.nan
        )
        b_scan_time_filtered_2[:, idx_grid] = b_scan_time_filtered_T

        im1 = ax1.imshow(
            b_scan_time_filtered_2,
            extent=(x_regular.min() - dx / 2, x_regular.max() + dx / 2, time_axis[-1], time_axis[0]),
            cmap='viridis',
            aspect='auto',
            interpolation='nearest',
            vmin=-0.002,
            vmax=0.002,
        )
        fig2.colorbar(im1, ax=ax1, label="Voltage (V)")
        ax1.set_title('Filtered')
        ax1.set_xlabel("Position (m)")
        ax1.set_ylabel("Time (s)")
        ax1.ticklabel_format(axis='y', style='sci', scilimits=(-6, -6))

        # Subplot 2: Envelope of Filtered
        b_scan_time_envelope_T = b_scan_time_envelope[:, :nt].T
        b_scan_time_envelope_2 = np.full(
            (b_scan_time_envelope_T.shape[0], len(x_regular)), np.nan
        )
        b_scan_time_envelope_2[:, idx_grid] = b_scan_time_envelope_T

        im2 = ax2.imshow(
            b_scan_time_envelope_2,
            extent=(x_regular.min() - dx / 2, x_regular.max() + dx / 2, time_axis[-1], time_axis[0]),
            cmap='viridis',
            aspect='auto',
            interpolation='nearest',
            vmin=0.0,
            vmax=0.002,
        )
        fig2.colorbar(im2, ax=ax2, label="Voltage (V)")
        ax2.set_title('Envelope of Filtered')
        ax2.set_xlabel("Position (m)")
        ax2.set_ylabel("Time (s)")
        ax2.ticklabel_format(axis='y', style='sci', scilimits=(-6, -6))

        plt.tight_layout()
        plt.show()

        # ---------------------------------------------------------------------
        # TIMING PRINTOUT
        # ---------------------------------------------------------------------
        print("\nMeasurement Summary:")
        print(f"Total B-Scan time: {total_measurement_time:.2f} s")
        if completed_positions > 0:
            print(f"Average time per A-Scan position: {total_measurement_time / completed_positions:.3f} s")

    except Exception as e:
        print(f"An error occurred during the sequence: {e}")

    finally:
        print("Releasing hardware...")
        if stage:
            try:
                stage.disconnect()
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


if __name__ == "__main__":
    main()

# %%
