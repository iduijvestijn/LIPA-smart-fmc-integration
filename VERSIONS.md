# Acquisition Pipeline & HDF5 Data Format Versions

This document tracks the evolution of the automated LIPA acquisition scripts (`src/routines/scanning_auto*.py`) and their corresponding HDF5 schemas so previous versions remain reproducible and future researchers have a clear, stable standard going forward.

---

## Comparison

| Aspect | **v1.0** (`legacy/scanning_auto.py`) | **v2.0** (`legacy/scanning_auto2.py`) | **v3.0** (`scanning_auto3.py`) — *Current Standard* |
| :--- | :--- | :--- | :--- |
| **Status** | Legacy / Archived | Legacy / Archived | **Active canonical pipeline** |
| **HDF5 Hierarchy** | Single root family: root attributes + `time_axis_s` + one `Sequence_XXX` group per scan position | LIPA-IO hierarchical groups: `MTD`, `SPM`, `DC` (+ optional `CSPM`) | LIPA-IO hierarchical groups: `MTD`, `SPM`, `DC` (raw file); separate derived `_cspm.h5` file for `CSPM` |
| **Units Standard** | Mixed (`mm` positions, `s` time axis, MHz magnitude stored under `*_hz`) | Mixed (`mm` positions, `µs` time axis, `mJ` laser energy, MHz magnitude stored under `*_hz`) | **Strictly base SI everywhere** (`m`, `s`, `Hz`, `J`, `V`, `Ω`, `m/s`) |
| **Sample Rate Saving** | Saved raw `.magnitude` (`125`, `80`) under `*_hz` | Saved raw `.magnitude` (`125`, `80`) under `*_hz` | Explicitly converted via `.to(units.Hz).magnitude` (`125e6`, `80e6`) |
| **Naming Convention** | Unit suffixes in names (`scan_positions_mm`, `stage_position_mm`) | Unit suffixes in names (`scan_positions_mm`, `time_axis_us`, `laser_energy_mj`) | **Unit-free SI-by-default names** (`scan_positions`, `time_axis`, `laser_energy`) + explicit `.attrs["units"]` on every HDF5 dataset |
| **CSPM / Raw Data Policy** | Not supported | Appended `CSPM` directly into the raw `.h5` file (`'a'` mode) | **Immutable raw data:** `cpsm_conversion.py` reads raw `'r'` and writes a new `<stem>_cspm.h5` file (omitting redundant raw stage positions) |
| **Data Cubes Saved** | `a_scan_semi_raw` per `Sequence_XXX` | Selectable `a_scan_raw`, `a_scan_semi_raw`, `a_scan_avg` under `DC` | Selectable `a_scan_raw` (`float32`), `a_scan_semi_raw`, `a_scan_avg` under `DC` (fixes v2 `int16` raw truncation & duplicate `semi_raw_ascans` bug) |

---

## Version Details & HDF5 Schemas

### Version 1.0 — `src/routines/legacy/scanning_auto.py`
The first automated integration of the Thorlabs KDC101 stage with the Spectrum AWG (`M2p.6576`) and DAQ (`M2p.5943-x4`).

```text
data_spm_YYYYMMDD_HHMMSS.h5
├── @operator, @version="1.0", @date
├── @awg_sample_rate_hz (125 — MHz magnitude bug), @daq_sample_rate_hz (80 — MHz magnitude bug)
├── @averages_per_position, @semi_raw_blocks, @averaging_block_size
├── time_axis_s                      # (N_samples,) in s
├── Sequence_000/
│   ├── @stage_position_mm           # scalar in mm
│   └── a_scan_semi_raw              # (N_blocks, N_samples) in V
├── Sequence_001/
│   └── ...
```

**Limitations addressed in v2.0:**
* Storing one HDF5 group per spatial position made loading full B-scans slower and harder to extend to 2D/FMC grids.
* Missing global laser/sample metadata (`laser_waveform`, `laser_prf`, `laser_energy`, `sample_material`).

---

### Version 2.0 — `src/routines/legacy/scanning_auto2.py`
Introduced the structured **LIPA-IO** group hierarchy (`MTD`, `SPM`, `DC`) modeled after Jen Jacobs LIPA IO design and the RCNDE MFMC standard, storing full B-scans as contiguous multidimensional arrays.

```text
data_spm_YYYYMMDD_HHMMSS.h5
├── MTD/
│   └── @operator, @version="2.0", @date, @sample_material, @laser_waveform,
│       @laser_prf_hz, @laser_energy_mj, @number_of_ascans, @number_of_positions,
│       @awg_sample_rate_hz (125 — MHz bug), @daq_sample_rate_hz (80 — MHz bug),
│       @averages_per_position, @semi_raw_blocks, @averaging_block_size
├── SPM/
│   ├── scan_positions_mm            # (N_pos,) in mm
│   └── time_axis_us                 # (N_samples,) in µs
├── DC/
│   ├── a_scan_raw                   # optional, (N_pos, N_ascans, N_samples) [int16 bug]
│   ├── a_scan_semi_raw              # optional, (N_pos, N_blocks, N_samples) in V
│   └── a_scan_avg                   # optional, (N_pos, N_samples) in V
└── [CSPM/]                          # previously appended in-place in 'a' mode
    └── absolute_positions_mm        # (N_pos,) in mm
```

**Limitations addressed in v3.0:**
1. **Unit mismatch bug:** `AWG_SAMPLE_RATE.magnitude` and `DAQ_SAMPLE_RATE.magnitude` wrote `125` and `80` (MHz) into attributes labeled `*_hz`.
2. **Mixed non-SI units:** Positions in `mm`, time in `µs`, energy in `mJ`, SAW velocities in `mm/µs`.
3. **Mutating raw files:** Appending `CSPM` directly into the raw `.h5` file violated raw-data immutability.
4. **Minor runtime bugs:** Unconditional `semi_raw_ascans.mean(axis=0)` crashed if `'semi_raw'` was omitted from `SAVE_FORMATS`; `raw_dataset` used `np.int16` instead of floating-point Volts; interrupted scans did not slice plotting arrays by `completed_positions`.

---

### Version 3.0 — `src/routines/scanning_auto3.py` (Current Standard)
Establishes the long-term research convention for this repository and future FMC extensions.

#### Engineering & Research Convention (v3.0+)
1. **SI-by-Default Everywhere:** All physical variables, calculations, metadata attributes, and HDF5 datasets strictly use base SI units:
   * Length / position: **`m`**
   * Time: **`s`**
   * Frequency / sample rate: **`Hz`**
   * Velocity: **`m/s`**
   * Energy: **`J`**
   * Voltage: **`V`**
   * Impedance: **`ohm`**
2. **Unit-Free Names + Self-Describing HDF5 `units` Attributes:**
   * Python constants and HDF5 datasets/attributes omit redundant unit suffixes (`SCAN_POSITIONS`, `scan_positions`, `time_axis`, `laser_energy`, `awg_sample_rate`).
   * Every HDF5 dataset carries an explicit `.attrs["units"]` (`"m"`, `"s"`, `"V"`), and `MTD.attrs["units_standard"] = "SI"`, following scientific HDF5 best practices (CF / NeXus / MFMC).
   * Whenever an external hardware API requires non-SI units (e.g., Thorlabs Kinesis `KDC101.move_abs()` expects `mm`), the conversion is performed explicitly at the driver call boundary (`stage.move_abs(pos * 1e3)`).
3. **Immutable Raw Data & Separate Derived CSPM Files:**
   * Raw acquisition files produced by `scanning_auto3.py` are **never modified** after acquisition.
   * `src/data_io/cpsm_conversion.py` opens the raw file read-only (`'r'`), computes absolute positions from the SAW arrival, and writes a new derived file (`<stem>_cspm.h5`) containing `CSPM/absolute_positions` while omitting the redundant raw `SPM/scan_positions` and recording `source_raw_file` in `MTD` for provenance.
4. **Manual & CSV Batch Execution (`src/data_io/load_csv.py`):**
   * `scanning_auto3.py` exposes `RUN_MODE` (`"manual"` or `"csv"`) and `PLOT_MODE` (`"live"`, `"full"`, or `"none"`) at the top of the script.
   * Each CSV row represents one **Measurement** (producing 1 immutable `.h5` file) containing 1 or more **Sequences** (`(tx_pos, rx_pos)` pairs).
   * Human-facing CSV headers use lab-friendly unit suffixes (`_mm`, `_us`, `_MHz`, `_kHz`, `_mJ`)—see `src/routines/measurement_plan_template.csv`—and are converted immediately into base SI inside `load_measurement_csv()` with upfront validation before connecting to hardware.
   * Position cells follow `np.arange(start, stop, step)` via `start/stop/step` (e.g., `6/12/0.2`), single point (`8` or `0/0/0`), or pipe-separated sparse lists (`6.0|6.4|7.2|11.6`) for Smart FMC.

#### v3.0 Raw Acquisition File (`scanning_auto3.py`)
```text
data_spm_YYYYMMDD_HHMMSS.h5   (IMMUTABLE RAW)
├── MTD/
│   └── @version="3.0", @units_standard="SI", @operator, @date, @sample_material,
│       @laser_waveform, @laser_prf (Hz), @laser_energy (J),
│       @awg_sample_rate (Hz), @daq_sample_rate (Hz),
│       @number_of_ascans, @number_of_positions,
│       @averages_per_position, @semi_raw_blocks, @averaging_block_size
├── SPM/
│   ├── scan_positions               # (N_pos,)  @units="m"
│   └── time_axis                    # (N_samples,)  @units="s"
└── DC/
    ├── a_scan_raw                   # optional, float32  @units="V"
    ├── a_scan_semi_raw              # optional, float64  @units="V"
    └── a_scan_avg                   # optional, float64  @units="V"
```

#### v3.0 Derived CSPM File (`src/data_io/cpsm_conversion.py`)
```text
data_spm_YYYYMMDD_HHMMSS_cspm.h5   (DERIVED)
├── MTD/
│   └── ... (all SI metadata copied from raw file)
│       @version="3.0", @units_standard="SI",
│       @source_raw_file, @cspm_created_date,
│       @initial_offset (m), @v_saw (m/s)
├── SPM/
│   └── time_axis                    # (N_samples,)  @units="s"
│       (raw scan_positions omitted as redundant)
├── CSPM/
│   └── absolute_positions           # (N_pos,)  @units="m"
└── DC/
    └── a_scan_avg / a_scan_semi_raw / a_scan_raw   @units="V"
```

---

## Unified Loading Across All Versions (`src/data_io/load_data_h5.py`)

`load_lipa_data(filepath)` automatically detects v1.0, v2.0, and v3.0 (raw or derived CSPM/combined) files and normalizes every quantity into the same SI-by-default Python dictionary:

| Key | Type & Units | Description |
| :--- | :--- | :--- |
| `time` | `np.ndarray` (`s`) | Time axis in seconds |
| `positions` | `np.ndarray` (`m`) | Primary spatial coordinate (`stage_positions` for raw files; `abs_positions` for v3 derived CSPM files) |
| `stage_positions` | `np.ndarray` (`m`, optional) | Raw stage positions (present on raw files) |
| `abs_positions` | `np.ndarray` (`m`, optional) | Computed absolute positions (present on CSPM/combined files) |
| `avg` / `semi_raw` / `raw` | `np.ndarray` (`V`, optional) | Ultrasonic waveform data cubes |
| `metadata` | `dict` (all SI) | Full normalized metadata (`awg_sample_rate`, `daq_sample_rate`, `laser_prf`, `laser_energy`, `initial_offset`, `v_saw`, etc.) |
| `material`, `laser_energy`, `laser_prf`, `awg_sample_rate`, `daq_sample_rate`, `initial_offset`, `v_saw` | scalars (SI, optional) | Convenience top-level aliases from `metadata` |
