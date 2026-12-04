"""Load and validate CSV measurement runners into base-SI MeasurementConfig objects.

Conventions:
-  CSV files use "lab" units with header suffixes
  (`_mm`, `_us`, `_ms`, `_MHz`, `_kHz`, `_mJ`). 
  Base-SI headers (`_m`, `_s`, `_Hz`, `_J`, or unit-free SI names) are also supported.
- All values are converted immediately to base SI units (`m`, `s`, `Hz`, `J`,
  `V`, `ohm`) in `MeasurementConfig`, keeping acquisition code and
  HDF5 outputs SI.
- Each CSV row defines one Measurement (which contains 1 or more Sequences
  defined by the `(tx_positions, rx_positions)` grid and saves to 1 raw
  LIPA-IO v3.0 `.h5` file).
- Range syntax follows NumPy `np.arange(start, stop, step)` half-open
  `[start, stop)` semantics:
    * Single stationary point:  `8`  or  `0/0/0`
    * Uniform arange sweep:     `6/12/0.2`  -> `np.arange(6.0, 12.0, 0.2)`
    * Sparse explicit list:     `6.0|6.4|7.2|11.8`  (for Smart / Sparse FMC)
"""

from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence, Union

import numpy as np


@dataclass(frozen=True)
class HardwareDefaults:
    """Fixed physical setup defaults (all physical values in base SI units)."""

    awg_device: str = "/dev/spcm0"
    daq_device: str = "/dev/spcm1"
    rx_stage_serial: str = "27266437"
    tx_stage_serial: str | None = None  # Set serial when 2nd linear stage is installed
    max_stage_travel: float = 12.0e-3   # m (Thorlabs Z812B 12 mm travel limit)
    settling_time: float = 0.1          # s

    # AWG defaults
    awg_sample_rate: float = 125e6      # Hz
    awg_waveform_duration: float = 100e-6  # s (auto-extended if record/train is longer)
    awg_output_load: float = 50.0       # ohm
    awg_ch1_amp: float = 2.5            # V (5.0 V * 0.5 for high-Z DAQ input)
    trigger_pulse_width: float = 1e-6   # s
    trigger_pulse_level_fraction: float = 1.0
    awg_ch2_amp: float = 2.5            # V
    train_level_fraction: float = 1.0
    train_pulse_width: float = 0.5e-6   # s
    train_delay: float = 0.0            # s

    # DAQ defaults
    daq_ch1_range: float = 10.0         # V
    daq_ch2_range: float = 0.2          # V
    daq_ch3_range: float = 10.0         # V
    daq_ch4_range: float = 10.0         # V
    daq_offset: float = 0.0             # V
    daq_timeout: float = 5.0            # s
    trigger_level_fraction: float = 0.5
    laser_period_margin: float = 1e-6   # s

    # Metadata & saving defaults
    sample_material: str = "Aluminum"
    laser_waveform: int = 19
    laser_prf: float = 10000.0          # Hz
    laser_energy: float = 0.28e-3       # J
    save_data: bool = True
    save_formats: tuple[str, ...] = ("semi_raw", "avg")
    file_prefix: str = "data_spm"
    save_dir: str = r"C:\LIPA_Project\LIPA_Data"


@dataclass
class MeasurementConfig:
    """Validated specification for one LIPA Measurement (all quantities in base SI)."""

    measurement_id: str | int
    rx_positions: np.ndarray            # m (1D array of interferometer stage positions)
    tx_positions: np.ndarray            # m (1D array of pulsed laser stage positions)
    pre_trigger_duration: float         # s (non-negative duration before t = 0)
    post_trigger_duration: float        # s (positive duration after t = 0)
    daq_sample_rate: float              # Hz
    number_of_ascans: int
    averaging_block_size: int
    train_pattern: list[int] = field(default_factory=lambda: [1])
    train_period: float = 10e-6         # s (slot length between pulses in train_pattern)
    train_delay: float = 0.0            # s
    train_pulse_width: float = 0.5e-6   # s
    awg_sample_rate: float = 125e6      # Hz
    awg_waveform_duration: float = 100e-6  # s
    settling_time: float = 0.1          # s

    # Metadata & output naming
    sample_material: str = "Aluminum"
    laser_waveform: int = 19
    laser_prf: float = 10000.0          # Hz
    laser_energy: float = 0.28e-3       # J
    save_data: bool = True
    save_formats: tuple[str, ...] = ("semi_raw", "avg")
    file_prefix: str = "data_spm"
    file_postfix: str = ""
    save_dir: str = r"C:\LIPA_Project\LIPA_Data"

    @property
    def record_duration(self) -> float:
        """Total DAQ recording length per A-scan in seconds."""
        return self.pre_trigger_duration + self.post_trigger_duration

    @property
    def laser_period(self) -> float:
        """Effective period between repeated AWG triggers in seconds."""
        return self.awg_waveform_duration

    @property
    def num_semi_raw(self) -> int:
        return self.number_of_ascans // self.averaging_block_size

    def sequence_pairs(self) -> list[tuple[float, float]]:
        """Return ordered `(tx_pos, rx_pos)` Sequence pairs in meters."""
        return [
            (float(tx), float(rx))
            for tx in self.tx_positions
            for rx in self.rx_positions
        ]

    def validate(self, hw: HardwareDefaults | None = None) -> None:
        """Validate all physical, memory, and hardware-safety constraints."""
        defaults = hw or HardwareDefaults()
        label = f"Measurement '{self.measurement_id}'"

        if self.rx_positions.ndim != 1 or self.rx_positions.size == 0:
            raise ValueError(f"{label}: rx_positions must be a non-empty 1D array.")
        if self.tx_positions.ndim != 1 or self.tx_positions.size == 0:
            raise ValueError(f"{label}: tx_positions must be a non-empty 1D array.")

        if np.any(self.rx_positions < -1e-9) or np.any(
            self.rx_positions > defaults.max_stage_travel + 1e-9
        ):
            raise ValueError(
                f"{label}: rx_positions ({self.rx_positions.min():.6f} m to "
                f"{self.rx_positions.max():.6f} m) exceed stage travel limit "
                f"[0, {defaults.max_stage_travel:.6f}] m."
            )

        if self.tx_positions.size > 1:
            if defaults.tx_stage_serial is None:
                raise ValueError(
                    f"{label}: multiple tx_positions requested ({self.tx_positions.size} points), "
                    "but tx_stage_serial is not configured in HardwareDefaults."
                )
            if np.any(self.tx_positions < -1e-9) or np.any(
                self.tx_positions > defaults.max_stage_travel + 1e-9
            ):
                raise ValueError(
                    f"{label}: tx_positions exceed stage travel limit "
                    f"[0, {defaults.max_stage_travel:.6f}] m."
                )

        if self.pre_trigger_duration < 0:
            raise ValueError(f"{label}: pre_trigger_duration must be >= 0 s.")
        if self.post_trigger_duration <= 0:
            raise ValueError(f"{label}: post_trigger_duration must be > 0 s.")
        if self.daq_sample_rate <= 0:
            raise ValueError(f"{label}: daq_sample_rate must be > 0 Hz.")
        if self.awg_sample_rate <= 0:
            raise ValueError(f"{label}: awg_sample_rate must be > 0 Hz.")

        if self.number_of_ascans <= 0:
            raise ValueError(f"{label}: number_of_ascans must be > 0.")
        if self.averaging_block_size <= 0:
            raise ValueError(f"{label}: averaging_block_size must be > 0.")
        if self.number_of_ascans % self.averaging_block_size != 0:
            raise ValueError(
                f"{label}: number_of_ascans ({self.number_of_ascans}) must be evenly "
                f"divisible by averaging_block_size ({self.averaging_block_size})."
            )

        if not self.train_pattern or any(bit not in (0, 1) for bit in self.train_pattern):
            raise ValueError(
                f"{label}: train_pattern must be a non-empty list of 0/1 integers."
            )
        if len(self.train_pattern) > 1 and self.train_period <= self.train_pulse_width:
            raise ValueError(
                f"{label}: train_period ({self.train_period:.3e} s) must exceed "
                f"train_pulse_width ({self.train_pulse_width:.3e} s) for multi-pulse patterns."
            )

        # Verify pulse train fits inside the AWG waveform and AWG period covers the DAQ record
        last_active_slots = [k for k, bit in enumerate(self.train_pattern) if bit]
        if last_active_slots:
            last_k = last_active_slots[-1]
            train_end = self.train_delay + last_k * self.train_period + self.train_pulse_width
            if train_end > self.awg_waveform_duration + 1e-12:
                raise ValueError(
                    f"{label}: pulse train ends at {train_end:.3e} s, exceeding "
                    f"awg_waveform_duration ({self.awg_waveform_duration:.3e} s)."
                )

        if self.awg_waveform_duration < self.record_duration:
            raise ValueError(
                f"{label}: awg_waveform_duration ({self.awg_waveform_duration:.3e} s) "
                f"must be >= record_duration ({self.record_duration:.3e} s)."
            )

        valid_formats = {"raw", "semi_raw", "avg"}
        unknown_formats = set(self.save_formats) - valid_formats
        if unknown_formats:
            raise ValueError(f"{label}: unknown save_formats {sorted(unknown_formats)}.")


# Unit scale factors to base SI (m, s, Hz, J)
_UNIT_SCALES: dict[str, float] = {
    "m": 1.0,
    "cm": 1e-2,
    "mm": 1e-3,
    "um": 1e-6,
    "s": 1.0,
    "ms": 1e-3,
    "us": 1e-6,
    "ns": 1e-9,
    "hz": 1.0,
    "khz": 1e3,
    "mhz": 1e6,
    "ghz": 1e9,
    "j": 1.0,
    "mj": 1e-3,
    "uj": 1e-6,
}

# Canonical field aliases (case-insensitive, after stripping unit suffix)
_FIELD_ALIASES: dict[str, str] = {
    "measurement": "measurement_id",
    "measurement_id": "measurement_id",
    "rx_positions": "rx_positions",
    "scan_positions": "rx_positions",
    "interferometer_stage_position": "rx_positions",
    "tx_positions": "tx_positions",
    "pulsed_laser_stage_position": "tx_positions",
    "pre_trigger_duration": "pre_trigger_duration",
    "post_trigger_duration": "post_trigger_duration",
    "daq_sample_rate": "daq_sample_rate",
    "awg_sample_rate": "awg_sample_rate",
    "awg_waveform_duration": "awg_waveform_duration",
    "number_of_ascans": "number_of_ascans",
    "averaging_block_size": "averaging_block_size",
    "train_pattern": "train_pattern",
    "train_period": "train_period",
    "slot_length": "train_period",
    "train_delay": "train_delay",
    "train_pulse_width": "train_pulse_width",
    "settling_time": "settling_time",
    "sample_material": "sample_material",
    "laser_waveform": "laser_waveform",
    "laser_prf": "laser_prf",
    "laser_energy": "laser_energy",
    "file_prefix": "file_prefix",
    "file_postfix": "file_postfix",
    "file_postfix_form": "file_postfix",
    "save_formats": "save_formats",
}


def _parse_header_column(raw_name: str) -> tuple[str | None, float]:
    """Map a CSV header (with optional unit suffix) to `(canonical_field, si_scale)`."""
    cleaned = raw_name.strip().lstrip("\ufeff")
    lower = cleaned.lower()

    if lower in _FIELD_ALIASES:
        return _FIELD_ALIASES[lower], 1.0

    # Check if the last underscore-delimited token is a known unit suffix
    if "_" in lower:
        base, suffix = lower.rsplit("_", 1)
        if suffix in _UNIT_SCALES and base in _FIELD_ALIASES:
            return _FIELD_ALIASES[base], _UNIT_SCALES[suffix]

    return None, 1.0


def parse_positions(raw_value: str, scale_to_m: float = 1.0) -> np.ndarray:
    """Parse a CSV position specification into a 1D NumPy array in meters (SI).

    Supported formats (before scaling by `scale_to_m`):
      - Single stationary value:      "8"       -> [8.0] * scale_to_m
      - Stationary triple (step = 0): "0/0/0"   -> [0.0] * scale_to_m
      - np.arange sweep:              "8/12/0.1" -> np.arange(8.0, 12.0, 0.1) * scale_to_m
      - Explicit sparse list:         "6|6.4|7.2|11.8" -> [6.0, 6.4, 7.2, 11.8] * scale_to_m
    """
    text = raw_value.strip()
    if not text:
        raise ValueError("Position field cannot be empty.")

    # Explicit sparse/non-uniform position list (pipe-separated or bracketed)
    if "|" in text:
        vals = [float(tok.strip()) for tok in text.split("|") if tok.strip()]
        if not vals:
            raise ValueError(f"Could not parse sparse position list: {raw_value!r}")
        return np.asarray(vals, dtype=float) * scale_to_m

    if text.startswith("[") and text.endswith("]"):
        inner = text[1:-1]
        sep = "|" if "|" in inner else ","
        vals = [float(tok.strip()) for tok in inner.split(sep) if tok.strip()]
        if not vals:
            raise ValueError(f"Could not parse bracketed position list: {raw_value!r}")
        return np.asarray(vals, dtype=float) * scale_to_m

    # Uniform range `start/stop/step` matching np.arange(start, stop, step)
    if "/" in text:
        parts = [p.strip() for p in text.split("/")]
        if len(parts) != 3:
            raise ValueError(
                f"Range specification {raw_value!r} must have 3 values 'start/stop/step' "
                "(or use '|' for an explicit position list)."
            )
        start, stop, step = (float(parts[0]), float(parts[1]), float(parts[2]))
        if step == 0.0:
            return np.array([start], dtype=float) * scale_to_m
        arr = np.arange(start, stop, step, dtype=float)
        if arr.size == 0:
            raise ValueError(
                f"np.arange({start}, {stop}, {step}) produced an empty position array."
            )
        return arr * scale_to_m

    # Single stationary position
    return np.array([float(text)], dtype=float) * scale_to_m


def parse_train_pattern(raw_value: str) -> list[int]:
    """Parse a pulse train pattern such as '1' or '0/1/1/0/1' into a list of 0/1 ints."""
    text = raw_value.strip()
    if not text:
        return [1]
    sep = "/" if "/" in text else ("|" if "|" in text else None)
    tokens = text.split(sep) if sep else [text]
    return [int(tok.strip()) for tok in tokens if tok.strip()]


def parse_save_formats(raw_value: str) -> tuple[str, ...]:
    """Parse save formats such as 'semi_raw/avg' or 'semi_raw|avg'."""
    text = raw_value.strip()
    if not text:
        return ("semi_raw", "avg")
    sep = "/" if "/" in text else ("|" if "|" in text else ",")
    return tuple(tok.strip() for tok in text.split(sep) if tok.strip())


def _detect_delimiter(sample_line: str) -> str:
    """Detect whether the CSV header uses ';' (European Excel) or ','."""
    if sample_line.count(";") >= sample_line.count(","):
        return ";" if ";" in sample_line else ","
    return ","


def load_measurement_csv(
    csv_path: Union[str, Path],
    defaults: HardwareDefaults | None = None,
) -> list[MeasurementConfig]:
    """Read and validate a CSV measurement plan into a list of base-SI MeasurementConfig objects."""
    path = Path(csv_path)
    if not path.is_file():
        raise FileNotFoundError(f"Measurement CSV not found: {path}")

    hw = defaults or HardwareDefaults()

    with path.open("r", encoding="utf-8-sig", newline="") as f:
        # Skip leading blank/comment lines to locate the header
        lines = [line for line in f if line.strip() and not line.lstrip().startswith("#")]

    if len(lines) < 2:
        raise ValueError(f"CSV file {path.name} must contain a header and at least one data row.")

    delimiter = _detect_delimiter(lines[0])
    reader = csv.DictReader(lines, delimiter=delimiter)
    if not reader.fieldnames:
        raise ValueError(f"Could not parse CSV header in {path.name}.")

    column_map: dict[str, tuple[str, float]] = {}
    unknown_columns: list[str] = []
    for raw_col in reader.fieldnames:
        if raw_col is None or not raw_col.strip():
            continue
        canonical, scale = _parse_header_column(raw_col)
        if canonical is None:
            unknown_columns.append(raw_col.strip())
        else:
            column_map[raw_col] = (canonical, scale)

    if unknown_columns:
        print(f"Warning: ignoring unrecognized CSV columns: {unknown_columns}")

    measurements: list[MeasurementConfig] = []

    for row_idx, raw_row in enumerate(reader, start=1):
        parsed: dict[str, Any] = {}
        for raw_col, (canonical, scale) in column_map.items():
            cell = (raw_row.get(raw_col) or "").strip()
            if not cell:
                continue

            if canonical in ("rx_positions", "tx_positions"):
                parsed[canonical] = parse_positions(cell, scale_to_m=scale)
            elif canonical == "train_pattern":
                parsed[canonical] = parse_train_pattern(cell)
            elif canonical == "save_formats":
                parsed[canonical] = parse_save_formats(cell)
            elif canonical in ("number_of_ascans", "averaging_block_size", "laser_waveform"):
                parsed[canonical] = int(round(float(cell)))
            elif canonical in ("measurement_id", "sample_material", "file_prefix", "file_postfix"):
                parsed[canonical] = cell
            elif canonical == "pre_trigger_duration":
                # Accept either negative (-1 us, Sjoerd's convention) or positive (1 us)
                parsed[canonical] = abs(float(cell)) * scale
            else:
                parsed[canonical] = float(cell) * scale

        pre_trig = parsed.get("pre_trigger_duration", 2e-6)
        post_trig = parsed.get("post_trigger_duration", 58e-6)
        record_dur = pre_trig + post_trig

        train_pattern = parsed.get("train_pattern", [1])
        train_period = parsed.get("train_period", 10e-6)
        train_delay = parsed.get("train_delay", hw.train_delay)
        train_pulse_width = parsed.get("train_pulse_width", hw.train_pulse_width)

        # Ensure AWG waveform duration covers both the DAQ recording and the full pulse train
        last_active = [k for k, bit in enumerate(train_pattern) if bit]
        train_end = (
            train_delay + last_active[-1] * train_period + train_pulse_width
            if last_active
            else 0.0
        )
        min_awg_duration = max(
            hw.awg_waveform_duration,
            record_dur + hw.laser_period_margin,
            train_end + hw.laser_period_margin,
        )
        awg_waveform_duration = parsed.get("awg_waveform_duration", min_awg_duration)

        # Clean optional file postfix (strip extensions like .lut or .h5 if supplied)
        raw_postfix = parsed.get("file_postfix", "")
        if raw_postfix:
            raw_postfix = Path(raw_postfix).stem

        meas = MeasurementConfig(
            measurement_id=parsed.get("measurement_id", row_idx),
            rx_positions=parsed.get("rx_positions", np.array([0.0], dtype=float)),
            tx_positions=parsed.get("tx_positions", np.array([0.0], dtype=float)),
            pre_trigger_duration=pre_trig,
            post_trigger_duration=post_trig,
            daq_sample_rate=parsed.get("daq_sample_rate", 80e6),
            number_of_ascans=parsed.get("number_of_ascans", 24576),
            averaging_block_size=parsed.get("averaging_block_size", 2048),
            train_pattern=train_pattern,
            train_period=train_period,
            train_delay=train_delay,
            train_pulse_width=train_pulse_width,
            awg_sample_rate=parsed.get("awg_sample_rate", hw.awg_sample_rate),
            awg_waveform_duration=awg_waveform_duration,
            settling_time=parsed.get("settling_time", hw.settling_time),
            sample_material=parsed.get("sample_material", hw.sample_material),
            laser_waveform=parsed.get("laser_waveform", hw.laser_waveform),
            laser_prf=parsed.get("laser_prf", hw.laser_prf),
            laser_energy=parsed.get("laser_energy", hw.laser_energy),
            save_data=hw.save_data,
            save_formats=parsed.get("save_formats", hw.save_formats),
            file_prefix=parsed.get("file_prefix", hw.file_prefix),
            file_postfix=raw_postfix,
            save_dir=hw.save_dir,
        )
        meas.validate(hw)
        measurements.append(meas)

    return measurements
