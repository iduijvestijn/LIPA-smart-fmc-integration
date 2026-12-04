"""LipaDataset class and HDF5 loader for LIPA-IO v1.0, v2.0, and v3.0 files (SI units).

Unit Convention (SI-by-default):
- All physical values stored on `LipaDataset` are in base SI units:
  meters (m), seconds (s), Hertz (Hz), Joules (J), Volts (V), m/s.
- Ultrasonic waveforms are unified into a single 3D Data Cube `a_scans` of
  shape `(n_sequences, n_stored, n_samples)` where `n_stored = number_of_ascans
  // averaging_block_size`:
    * Raw:            averaging_block_size == 1                -> n_stored == N_total
    * Semi-raw:       1 < averaging_block_size < N_total       -> 1 < n_stored < N_total
    * Fully averaged: averaging_block_size == N_total          -> n_stored == 1
- Legacy v1.0, v2.0, and early v3.0 files (`a_scan_raw`, `a_scan_semi_raw`,
  `a_scan_avg`, mm/us/mJ units) are automatically normalized into this layout.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Union

import h5py
import matplotlib.pyplot as plt
import numpy as np


def _decode_attr(value: Any) -> Any:
    """Decode HDF5 byte strings and unwrap NumPy scalars."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.generic):
        return value.item()
    return value


def _normalize_sample_rate(value: Any, units_standard: str | None, legacy_key: bool) -> float:
    """Return sample rate in Hz, fixing legacy v1/v2 files that stored MHz values under *_hz."""
    rate = float(_decode_attr(value))
    if legacy_key and units_standard != "SI" and 0.0 < rate < 1e4:
        return rate * 1e6
    return rate


def normalize_mtd_attrs(raw_attrs: Any) -> dict[str, Any]:
    """Normalize HDF5 metadata attributes to v3.0 SI-by-default keys and base SI units."""
    attrs = {key: _decode_attr(val) for key, val in raw_attrs.items()}
    units_standard = attrs.get("units_standard")
    normalized: dict[str, Any] = {}

    legacy_renames = {
        "awg_sample_rate_hz",
        "daq_sample_rate_hz",
        "laser_prf_hz",
        "laser_energy_j",
        "laser_energy_mj",
        "initial_offset_m",
        "initial_offset_mm",
        "v_saw_m_s",
        "v_saw_mm_us",
        "semi_raw_blocks",
    }
    for key, val in attrs.items():
        if key not in legacy_renames:
            normalized[key] = val

    if "n_stored" in attrs:
        normalized["n_stored"] = int(attrs["n_stored"])
    elif "semi_raw_blocks" in attrs:
        normalized["n_stored"] = int(attrs["semi_raw_blocks"])

    # Sample rates -> Hz
    if "awg_sample_rate" in attrs:
        normalized["awg_sample_rate"] = float(attrs["awg_sample_rate"])
    elif "awg_sample_rate_hz" in attrs:
        normalized["awg_sample_rate"] = _normalize_sample_rate(
            attrs["awg_sample_rate_hz"], units_standard, legacy_key=True
        )

    if "daq_sample_rate" in attrs:
        normalized["daq_sample_rate"] = float(attrs["daq_sample_rate"])
    elif "daq_sample_rate_hz" in attrs:
        normalized["daq_sample_rate"] = _normalize_sample_rate(
            attrs["daq_sample_rate_hz"], units_standard, legacy_key=True
        )

    # Laser PRF -> Hz
    if "laser_prf" in attrs:
        normalized["laser_prf"] = float(attrs["laser_prf"])
    elif "laser_prf_hz" in attrs:
        normalized["laser_prf"] = float(attrs["laser_prf_hz"])

    # Laser energy -> J
    if "laser_energy" in attrs:
        normalized["laser_energy"] = float(attrs["laser_energy"])
    elif "laser_energy_j" in attrs:
        normalized["laser_energy"] = float(attrs["laser_energy_j"])
    elif "laser_energy_mj" in attrs:
        normalized["laser_energy"] = float(attrs["laser_energy_mj"]) * 1e-3

    # Initial offset -> m
    if "initial_offset" in attrs:
        normalized["initial_offset"] = float(attrs["initial_offset"])
    elif "initial_offset_m" in attrs:
        normalized["initial_offset"] = float(attrs["initial_offset_m"])
    elif "initial_offset_mm" in attrs:
        normalized["initial_offset"] = float(attrs["initial_offset_mm"]) * 1e-3

    # SAW velocity -> m/s
    if "v_saw" in attrs:
        normalized["v_saw"] = float(attrs["v_saw"])
    elif "v_saw_m_s" in attrs:
        normalized["v_saw"] = float(attrs["v_saw_m_s"])
    elif "v_saw_mm_us" in attrs:
        normalized["v_saw"] = float(attrs["v_saw_mm_us"]) * 1e3

    normalized["units_standard"] = "SI"
    return normalized


def read_time_axis(group: h5py.Group) -> np.ndarray:
    """Read a time axis dataset and return it in seconds (SI)."""
    if "time_axis" in group:
        ds = group["time_axis"]
        scale = 1e-6 if _decode_attr(ds.attrs.get("units", "s")) in ("us", "µs") else 1.0
        return np.asarray(ds[:], dtype=float) * scale
    if "time_axis_s" in group:
        return np.asarray(group["time_axis_s"][:], dtype=float)
    if "time_axis_us" in group:
        return np.asarray(group["time_axis_us"][:], dtype=float) * 1e-6
    raise KeyError("Could not find 'time_axis', 'time_axis_s', or 'time_axis_us' in HDF5 group.")


def read_stage_positions(spm_group: h5py.Group) -> np.ndarray | None:
    """Read raw RX stage positions from SPM in meters (SI), or return None if absent."""
    if "scan_positions" in spm_group:
        ds = spm_group["scan_positions"]
        scale = 1e-3 if _decode_attr(ds.attrs.get("units", "m")) == "mm" else 1.0
        return np.asarray(ds[:], dtype=float) * scale
    if "scan_positions_m" in spm_group:
        return np.asarray(spm_group["scan_positions_m"][:], dtype=float)
    if "scan_positions_mm" in spm_group:
        return np.asarray(spm_group["scan_positions_mm"][:], dtype=float) * 1e-3
    return None


def read_tx_positions(spm_group: h5py.Group) -> np.ndarray | None:
    """Read TX stage positions from SPM in meters (SI), or return None if absent."""
    if "tx_positions" in spm_group:
        ds = spm_group["tx_positions"]
        scale = 1e-3 if _decode_attr(ds.attrs.get("units", "m")) == "mm" else 1.0
        return np.asarray(ds[:], dtype=float) * scale
    return None


def read_abs_positions(cspm_group: h5py.Group) -> np.ndarray:
    """Read computed absolute positions from CSPM in meters (SI)."""
    if "absolute_positions" in cspm_group:
        ds = cspm_group["absolute_positions"]
        scale = 1e-3 if _decode_attr(ds.attrs.get("units", "m")) == "mm" else 1.0
        return np.asarray(ds[:], dtype=float) * scale
    if "absolute_positions_m" in cspm_group:
        return np.asarray(cspm_group["absolute_positions_m"][:], dtype=float)
    if "absolute_positions_mm" in cspm_group:
        return np.asarray(cspm_group["absolute_positions_mm"][:], dtype=float) * 1e-3
    raise KeyError(
        "Could not find 'absolute_positions', 'absolute_positions_m', or "
        "'absolute_positions_mm' in CSPM group."
    )


def _read_unified_dc(dc_group: h5py.Group) -> np.ndarray:
    """Read the DC group into a unified 3D array `(n_sequences, n_stored, n_samples)`."""
    if "a_scans" in dc_group:
        arr = np.asarray(dc_group["a_scans"][:])
        return arr[:, np.newaxis, :] if arr.ndim == 2 else arr

    # Legacy fallback: prefer the least-averaged cube so no data is discarded
    for key in ("a_scan_raw", "a_scan_semi_raw", "a_scan_avg"):
        if key in dc_group:
            arr = np.asarray(dc_group[key][:])
            return arr[:, np.newaxis, :] if arr.ndim == 2 else arr

    raise KeyError(
        f"No recognized A-scan dataset found in DC group (found: {list(dc_group.keys())})."
    )


@dataclass
class LipaDataset:
    """In-memory representation of a LIPA-IO HDF5 measurement (all quantities in SI)."""

    time: np.ndarray                          # (n_samples,) in s
    positions: np.ndarray                     # (n_sequences,) primary spatial axis in m
    a_scans: np.ndarray                       # (n_sequences, n_stored, n_samples) in V
    metadata: dict[str, Any]                  # normalized SI metadata attributes
    stage_positions: np.ndarray | None = None # (n_sequences,) raw RX stage positions in m
    tx_positions: np.ndarray | None = None    # (n_sequences,) TX stage positions in m
    abs_positions: np.ndarray | None = None   # (n_sequences,) CSPM absolute positions in m
    source_path: Path | None = None

    def __post_init__(self) -> None:
        self.time = np.asarray(self.time, dtype=float)
        self.positions = np.asarray(self.positions, dtype=float)
        self.a_scans = np.asarray(self.a_scans)

        if self.a_scans.ndim == 2:
            self.a_scans = self.a_scans[:, np.newaxis, :]
        if self.a_scans.ndim != 3:
            raise ValueError(
                f"a_scans must be 3D (n_sequences, n_stored, n_samples), got shape {self.a_scans.shape}."
            )
        if self.time.ndim != 1 or self.a_scans.shape[2] != self.time.size:
            raise ValueError(
                f"time length ({self.time.size}) does not match a_scans time axis ({self.a_scans.shape[2]})."
            )
        if self.positions.ndim != 1 or self.a_scans.shape[0] != self.positions.size:
            raise ValueError(
                f"positions length ({self.positions.size}) does not match a_scans sequences ({self.a_scans.shape[0]})."
            )

    # --- Structural properties -----------------------------------------------
    @property
    def n_sequences(self) -> int:
        return int(self.a_scans.shape[0])

    @property
    def n_stored(self) -> int:
        return int(self.a_scans.shape[1])

    @property
    def n_samples(self) -> int:
        return int(self.a_scans.shape[2])

    @property
    def has_cspm(self) -> bool:
        return self.abs_positions is not None

    @property
    def b_scan(self) -> np.ndarray:
        """Averaged 2D B-scan `(n_sequences, n_samples)` in Volts."""
        if self.n_stored == 1:
            return np.asarray(self.a_scans[:, 0, :], dtype=float)
        return np.mean(self.a_scans, axis=1, dtype=float)

    # --- Physical axis properties (SI) ---------------------------------------
    @property
    def dt(self) -> float:
        """Sampling interval in seconds."""
        if self.time.size < 2:
            raise ValueError("Cannot compute dt with fewer than 2 time samples.")
        return float(self.time[1] - self.time[0])

    @property
    def fs(self) -> float:
        """Sampling frequency in Hz."""
        return 1.0 / self.dt

    @property
    def dx(self) -> float:
        """Minimum positive spatial pitch in meters (falls back to 1e-3 m for 1 point)."""
        coords = self.abs_positions if self.abs_positions is not None else self.positions
        if coords.size < 2:
            return 1e-3
        diffs = np.diff(np.sort(np.unique(coords)))
        positive = diffs[diffs > 0]
        return float(np.min(positive)) if positive.size > 0 else 1e-3

    # --- Convenience metadata properties (SI) --------------------------------
    @property
    def material(self) -> str:
        return str(self.metadata.get("sample_material", "Unknown"))

    @property
    def daq_sample_rate(self) -> float | None:
        val = self.metadata.get("daq_sample_rate")
        return float(val) if val is not None else None

    @property
    def awg_sample_rate(self) -> float | None:
        val = self.metadata.get("awg_sample_rate")
        return float(val) if val is not None else None

    @property
    def laser_energy(self) -> float | None:
        val = self.metadata.get("laser_energy")
        return float(val) if val is not None else None

    @property
    def laser_prf(self) -> float | None:
        val = self.metadata.get("laser_prf")
        return float(val) if val is not None else None

    @property
    def initial_offset(self) -> float | None:
        val = self.metadata.get("initial_offset")
        return float(val) if val is not None else None

    @property
    def v_saw(self) -> float | None:
        val = self.metadata.get("v_saw")
        return float(val) if val is not None else None

    @property
    def number_of_ascans(self) -> int | None:
        val = self.metadata.get("number_of_ascans", self.metadata.get("averages_per_position"))
        return int(val) if val is not None else None

    @property
    def averaging_block_size(self) -> int | None:
        val = self.metadata.get("averaging_block_size")
        return int(val) if val is not None else None

    # --- Constructor from HDF5 -----------------------------------------------
    @classmethod
    def from_h5(cls, filepath: Union[str, Path]) -> LipaDataset:
        """Load a LIPA-IO HDF5 file (v1.0, v2.0, or v3.0) into a normalized SI LipaDataset."""
        path = Path(filepath)

        with h5py.File(str(path), "r") as h5f:
            if "SPM" in h5f and "DC" in h5f:
                metadata = (
                    normalize_mtd_attrs(h5f["MTD"].attrs)
                    if "MTD" in h5f
                    else {"units_standard": "SI"}
                )
                time_axis = read_time_axis(h5f["SPM"])
                stage_pos = read_stage_positions(h5f["SPM"])
                tx_pos = read_tx_positions(h5f["SPM"])
                abs_pos = read_abs_positions(h5f["CSPM"]) if "CSPM" in h5f else None

                if stage_pos is not None:
                    primary_pos = stage_pos
                elif abs_pos is not None:
                    primary_pos = abs_pos
                else:
                    raise KeyError(
                        f"Neither stage positions nor CSPM absolute positions found in {path}."
                    )

                a_scans = _read_unified_dc(h5f["DC"])
                return cls(
                    time=time_axis,
                    positions=primary_pos,
                    a_scans=a_scans,
                    metadata=metadata,
                    stage_positions=stage_pos,
                    tx_positions=tx_pos,
                    abs_positions=abs_pos,
                    source_path=path,
                )

            # Legacy v1.0 schema (root attrs + Sequence_XXX groups)
            seq_keys = sorted(key for key in h5f.keys() if key.startswith("Sequence_"))
            if not seq_keys:
                raise ValueError(
                    f"Unrecognized HDF5 schema in {path}. Expected 'SPM'/'DC' or 'Sequence_*' groups."
                )

            metadata = normalize_mtd_attrs(h5f.attrs)
            time_axis = read_time_axis(h5f)
            positions_list: list[float] = []
            traces: list[np.ndarray] = []

            for seq_key in seq_keys:
                seq_grp = h5f[seq_key]
                if "stage_position" in seq_grp.attrs:
                    positions_list.append(float(_decode_attr(seq_grp.attrs["stage_position"])))
                elif "stage_position_m" in seq_grp.attrs:
                    positions_list.append(float(_decode_attr(seq_grp.attrs["stage_position_m"])))
                elif "stage_position_mm" in seq_grp.attrs:
                    positions_list.append(
                        float(_decode_attr(seq_grp.attrs["stage_position_mm"])) * 1e-3
                    )
                else:
                    raise KeyError(f"Missing stage position attribute on {seq_key}.")

                for key in ("a_scans", "a_scan_raw", "a_scan_semi_raw", "a_scan_avg"):
                    if key in seq_grp:
                        arr = np.asarray(seq_grp[key][:])
                        traces.append(arr[np.newaxis, :] if arr.ndim == 1 else arr)
                        break
                else:
                    raise KeyError(f"No A-scan dataset found in {seq_key}.")

            stage_pos = np.asarray(positions_list, dtype=float)
            a_scans = np.stack(traces, axis=0)
            return cls(
                time=time_axis,
                positions=stage_pos,
                a_scans=a_scans,
                metadata=metadata,
                stage_positions=stage_pos,
                source_path=path,
            )


def load_lipa_data(filepath: Union[str, Path]) -> LipaDataset:
    """Convenience wrapper around `LipaDataset.from_h5`."""
    return LipaDataset.from_h5(filepath)


# --- Example Usage ---
if __name__ == "__main__":
    thesis_root = Path(__file__).resolve().parents[4]
    sample_path = (
        thesis_root / "data" / "LIPA_data" / "20261112" / "data_spm_20261112_142402_LIPAIO.h5"
    )
    data = LipaDataset.from_h5(sample_path)

    plt.plot(data.time, data.b_scan[0])
    plt.title(f"A-Scan at {data.positions[0]:.6f} m ({data.material})")
    plt.xlabel("Time (s)")
    plt.ylabel("Voltage (V)")
    plt.show()
