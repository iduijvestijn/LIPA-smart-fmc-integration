"""Generate a new LIPA-IO v3.0 HDF5 file with CSPM absolute positions (SI units).

Immutable Raw Data:
- The input raw measurement file is opened in read-only mode ('r')
  and is NEVER modified.
- A new derived HDF5 file (default: `<stem>_cspm.h5`) is written containing:
    * MTD: SI-normalized metadata + provenance (`source_raw_file`,
      `initial_offset`, `v_saw`, `version = "3.0"`, `units_standard = "SI"`).
    * SPM: `time_axis` (s) — raw stage positions are intentionally omitted as
      redundant once absolute positions are computed.
    * CSPM: `absolute_positions` (m).
    * DC: copied measurement data cubes (V).
"""

from pathlib import Path
import time
from typing import Mapping, Union

import h5py
import numpy as np
from scipy.signal import hilbert

from data_io.load_data_h5 import load_lipa_data

# Surface acoustic wave velocities in base SI units (m/s)
SAW_VELOCITIES: dict[str, float] = {
    "Aluminum": 2900.0,
    "Steel": 2980.0,
}


def create_cspm_file(
    raw_path: Union[str, Path],
    output_path: Union[str, Path, None] = None,
    saw_velocities: Mapping[str, float] = SAW_VELOCITIES,
    min_time: float = 0.5e-6,
    default_v_saw: float = 2900.0,
) -> Path:
    """Compute absolute positions (m) from SAW arrival and write a new v3.0 CSPM HDF5 file."""
    source_path = Path(raw_path)
    target_path = (
        Path(output_path)
        if output_path is not None
        else source_path.with_name(f"{source_path.stem}_cspm{source_path.suffix}")
    )

    if target_path.resolve() == source_path.resolve():
        raise ValueError(
            "Output path must differ from raw_path; raw measurement files must never be overwritten."
        )

    # Read input strictly read-only and normalized to base SI units
    dataset = load_lipa_data(source_path)
    metadata = dict(dataset["metadata"])
    material = metadata.get("sample_material", "Steel")
    v_saw = float(saw_velocities.get(material, default_v_saw))

    time_axis = dataset["time"]
    stage_positions = dataset.get("stage_positions", dataset["positions"])

    # Use the first A-scan to determine the initial source-receiver offset
    if "avg" in dataset:
        first_a_scan = dataset["avg"][0, :]
    elif "semi_raw" in dataset:
        first_a_scan = np.mean(dataset["semi_raw"][0, :, :], axis=0)
    elif "raw" in dataset:
        first_a_scan = np.mean(dataset["raw"][0, :, :], axis=0)
    else:
        raise KeyError(f"No ultrasonic data cube found in {source_path}.")

    # Compute Hilbert envelope and find SAW peak (ignoring early trigger crosstalk)
    envelope = np.abs(hilbert(first_a_scan))
    valid_indices = np.where(time_axis > min_time)[0]
    if valid_indices.size == 0:
        raise ValueError(f"No time samples found after min_time={min_time:.3e} s.")

    peak_idx = valid_indices[np.argmax(envelope[valid_indices])]
    t_saw_arrival = float(time_axis[peak_idx])

    initial_offset = t_saw_arrival * v_saw
    absolute_positions = stage_positions + initial_offset

    print("--- CSPM CONVERSION (v3.0, Non-Destructive, SI) ---")
    print(f"Source raw file: {source_path.name}")
    print(f"Material: {material} | v_SAW: {v_saw:.1f} m/s")
    print(f"SAW arrival at position 0: {t_saw_arrival:.6e} s")
    print(f"Calculated initial offset: {initial_offset:.6f} m")

    # Write a new self-contained derived v3.0 HDF5 file (raw file remains untouched)
    with h5py.File(str(target_path), "w") as h5_out:
        mtd = h5_out.create_group("MTD")
        for key, val in metadata.items():
            mtd.attrs[key] = val
        mtd.attrs["version"] = "3.0"
        mtd.attrs["units_standard"] = "SI"
        mtd.attrs["source_raw_file"] = source_path.name
        mtd.attrs["cspm_created_date"] = time.strftime("%Y-%m-%d %H:%M:%S")
        mtd.attrs["initial_offset"] = initial_offset
        mtd.attrs["v_saw"] = v_saw

        # SPM retains shared time axis only (raw stage positions omitted as redundant)
        spm = h5_out.create_group("SPM")
        time_ds = spm.create_dataset("time_axis", data=time_axis)
        time_ds.attrs["units"] = "s"

        # CSPM holds computed absolute spatial coordinates
        cspm = h5_out.create_group("CSPM")
        abs_ds = cspm.create_dataset("absolute_positions", data=absolute_positions)
        abs_ds.attrs["units"] = "m"

        # DC carries measurement data cubes so the derived file is directly usable
        dc = h5_out.create_group("DC")
        for key, dc_name in (
            ("raw", "a_scan_raw"),
            ("semi_raw", "a_scan_semi_raw"),
            ("avg", "a_scan_avg"),
        ):
            if key in dataset:
                ds = dc.create_dataset(dc_name, data=dataset[key])
                ds.attrs["units"] = "V"

    print(f"Saved derived CSPM file to: {target_path}")
    return target_path


if __name__ == "__main__":
    thesis_root = Path(__file__).resolve().parents[4]
    raw_file = (
        thesis_root
        / "data"
        / "LIPA_data"
        / "20261130"
        / "steel_sample_20261130_171712.h5"
    )
    create_cspm_file(raw_file)
