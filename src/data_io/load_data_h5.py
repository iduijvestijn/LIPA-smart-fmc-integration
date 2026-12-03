"""Read LIPA-IO HDF5 measurement files (v1.0, v2.0, and v3.0) in base SI units.

Unit Convention (SI-by-default):
- All physical values returned by `load_lipa_data` are in base SI units:
  meters (m), seconds (s), Hertz (Hz), Joules (J), Volts (V), m/s.
- Dictionary keys omit redundant unit suffixes (`time`, `positions`,
  `abs_positions`, `awg_sample_rate`, `daq_sample_rate`, `laser_energy`, etc.).
- Legacy v1.0 and v2.0 files (using mm, us, mJ, or MHz stored under *_hz) are
  automatically converted to SI on read.
"""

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
    }
    for key, val in attrs.items():
        if key not in legacy_renames:
            normalized[key] = val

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
    """Read raw stage positions from SPM in meters (SI), or return None if absent."""
    if "scan_positions" in spm_group:
        ds = spm_group["scan_positions"]
        scale = 1e-3 if _decode_attr(ds.attrs.get("units", "m")) == "mm" else 1.0
        return np.asarray(ds[:], dtype=float) * scale
    if "scan_positions_m" in spm_group:
        return np.asarray(spm_group["scan_positions_m"][:], dtype=float)
    if "scan_positions_mm" in spm_group:
        return np.asarray(spm_group["scan_positions_mm"][:], dtype=float) * 1e-3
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


def load_lipa_data(filepath: Union[str, Path]) -> dict[str, Any]:
    """Read LIPA-IO HDF5 files (v1.0, v2.0, or v3.0) and return all quantities in SI units.

    Returned keys (all physical values in base SI: m, s, Hz, J, V, m/s):
        time: 1D array of time samples (s).
        positions: Primary 1D spatial coordinate array (m) — uses `abs_positions`
            when raw stage positions are omitted (v3 derived CSPM files), otherwise
            uses stage positions.
        stage_positions: Raw stage positions (m), present for raw acquisition files.
        abs_positions: Computed absolute positions (m), present when CSPM exists.
        raw / semi_raw / avg: Voltage arrays (V), whichever cubes exist.
        metadata: Normalized SI metadata dictionary.
        Convenience top-level metadata keys (when present): material, laser_energy,
            laser_prf, awg_sample_rate, daq_sample_rate, initial_offset, v_saw.
    """
    data: dict[str, Any] = {}

    with h5py.File(str(filepath), "r") as h5f:
        if "SPM" in h5f and "DC" in h5f:
            # --- LIPA-IO v2.0 / v3.0 structure (MTD / SPM / DC / optional CSPM) ---
            metadata = (
                normalize_mtd_attrs(h5f["MTD"].attrs)
                if "MTD" in h5f
                else {"units_standard": "SI"}
            )
            data["metadata"] = metadata
            data["time"] = read_time_axis(h5f["SPM"])

            stage_pos = read_stage_positions(h5f["SPM"])
            if stage_pos is not None:
                data["stage_positions"] = stage_pos

            if "CSPM" in h5f:
                data["abs_positions"] = read_abs_positions(h5f["CSPM"])

            if stage_pos is not None:
                data["positions"] = stage_pos
            elif "abs_positions" in data:
                data["positions"] = data["abs_positions"]
            else:
                raise KeyError(
                    f"Neither stage positions ('SPM/scan_positions*') nor computed "
                    f"positions ('CSPM/absolute_positions*') found in {filepath}."
                )

            dc_group = h5f["DC"]
            available_formats = list(dc_group.keys())
            print(f"Available data cubes: {available_formats}")

            if "a_scan_raw" in available_formats:
                data["raw"] = np.asarray(dc_group["a_scan_raw"][:])
            if "a_scan_semi_raw" in available_formats:
                data["semi_raw"] = np.asarray(dc_group["a_scan_semi_raw"][:])
            if "a_scan_avg" in available_formats:
                data["avg"] = np.asarray(dc_group["a_scan_avg"][:])
        else:
            # --- LIPA-IO v1.0 structure (root attrs + Sequence_XXX groups) ---
            seq_keys = sorted(key for key in h5f.keys() if key.startswith("Sequence_"))
            if not seq_keys:
                raise ValueError(
                    f"Unrecognized HDF5 schema in {filepath}. Expected 'SPM'/'DC' or 'Sequence_*' groups."
                )

            metadata = normalize_mtd_attrs(h5f.attrs)
            data["metadata"] = metadata
            data["time"] = read_time_axis(h5f)

            positions = []
            raw_list = []
            semi_raw_list = []
            avg_list = []

            for seq_key in seq_keys:
                seq_grp = h5f[seq_key]
                if "stage_position" in seq_grp.attrs:
                    positions.append(float(_decode_attr(seq_grp.attrs["stage_position"])))
                elif "stage_position_m" in seq_grp.attrs:
                    positions.append(float(_decode_attr(seq_grp.attrs["stage_position_m"])))
                elif "stage_position_mm" in seq_grp.attrs:
                    positions.append(float(_decode_attr(seq_grp.attrs["stage_position_mm"])) * 1e-3)
                else:
                    raise KeyError(
                        f"Missing stage position attribute on {seq_key}."
                    )

                if "a_scan_raw" in seq_grp:
                    raw_list.append(np.asarray(seq_grp["a_scan_raw"][:]))
                if "a_scan_semi_raw" in seq_grp:
                    semi_raw_list.append(np.asarray(seq_grp["a_scan_semi_raw"][:]))
                if "a_scan_avg" in seq_grp:
                    avg_list.append(np.asarray(seq_grp["a_scan_avg"][:]))

            stage_pos = np.asarray(positions, dtype=float)
            data["stage_positions"] = stage_pos
            data["positions"] = stage_pos
            if raw_list:
                data["raw"] = np.stack(raw_list, axis=0)
            if semi_raw_list:
                data["semi_raw"] = np.stack(semi_raw_list, axis=0)
            if avg_list:
                data["avg"] = np.stack(avg_list, axis=0)

        # Expose key SI metadata fields at the top level when present
        if "sample_material" in metadata:
            data["material"] = metadata["sample_material"]
        for key in (
            "laser_energy",
            "laser_prf",
            "awg_sample_rate",
            "daq_sample_rate",
            "initial_offset",
            "v_saw",
        ):
            if key in metadata:
                data[key] = metadata[key]

    return data


# --- Example Usage ---
if __name__ == "__main__":
    thesis_root = Path(__file__).resolve().parents[4]
    sample_path = thesis_root / "data" / "LIPA_data" / "20261112" / "data_spm_20261112_142402_LIPAIO.h5"
    dataset = load_lipa_data(sample_path)

    trace = (
        dataset["avg"][0, :]
        if "avg" in dataset
        else np.mean(dataset["semi_raw"][0, :, :], axis=0)
    )
    material = dataset.get("material", "Unknown")

    plt.plot(dataset["time"], trace)
    plt.title(f"A-Scan at {dataset['positions'][0]:.6f} m ({material})")
    plt.xlabel("Time (s)")
    plt.ylabel("Voltage (V)")
    plt.show()
