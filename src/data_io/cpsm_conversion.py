"""Generate a new LIPA-IO v3.0 HDF5 file with CSPM absolute positions (SI units).

Design Principle (Immutable Raw Data):
- The input raw measurement file is opened strictly read-only and NEVER modified.
- A new derived HDF5 file (default: `<stem>_cspm.h5`) is written containing:
    * MTD: SI-normalized metadata + provenance (`source_raw_file`,
      `initial_offset`, `v_saw`, `version = "3.0"`, `units_standard = "SI"`).
    * SPM: `time_axis` (s) (and `tx_positions` if present); raw RX stage
      positions are omitted as redundant once absolute positions are computed.
    * CSPM: `absolute_positions` (m).
    * DC: unified `a_scans` cube `(n_sequences, n_stored, n_samples)` (V, float32).
"""

from pathlib import Path
import time
from typing import Mapping, Union

import h5py
import numpy as np
from scipy.signal import hilbert

from data_io.load_data_h5 import LipaDataset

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

    data = LipaDataset.from_h5(source_path)
    material = data.metadata.get("sample_material", "Steel")
    v_saw = float(saw_velocities.get(material, default_v_saw))
    stage_positions = (
        data.stage_positions if data.stage_positions is not None else data.positions
    )

    # Compute Hilbert envelope of the first averaged A-scan and locate SAW peak
    envelope = np.abs(hilbert(data.b_scan[0]))
    valid_indices = np.where(data.time > min_time)[0]
    if valid_indices.size == 0:
        raise ValueError(f"No time samples found after min_time={min_time:.3e} s.")

    peak_idx = valid_indices[np.argmax(envelope[valid_indices])]
    t_saw_arrival = float(data.time[peak_idx])
    initial_offset = t_saw_arrival * v_saw
    absolute_positions = stage_positions + initial_offset

    print("--- CSPM CONVERSION (v3.0, Non-Destructive, SI) ---")
    print(f"Source raw file: {source_path.name}")
    print(f"Material: {material} | v_SAW: {v_saw:.1f} m/s")
    print(f"SAW arrival at position 0: {t_saw_arrival:.6e} s")
    print(f"Calculated initial offset: {initial_offset:.6f} m")

    with h5py.File(str(target_path), "w") as h5_out:
        mtd = h5_out.create_group("MTD")
        for key, val in data.metadata.items():
            mtd.attrs[key] = val
        mtd.attrs["version"] = "3.0"
        mtd.attrs["units_standard"] = "SI"
        mtd.attrs["source_raw_file"] = source_path.name
        mtd.attrs["cspm_created_date"] = time.strftime("%Y-%m-%d %H:%M:%S")
        mtd.attrs["initial_offset"] = initial_offset
        mtd.attrs["v_saw"] = v_saw
        mtd.attrs["n_stored"] = data.n_stored

        spm = h5_out.create_group("SPM")
        time_ds = spm.create_dataset("time_axis", data=data.time)
        time_ds.attrs["units"] = "s"
        if data.tx_positions is not None:
            tx_ds = spm.create_dataset("tx_positions", data=data.tx_positions)
            tx_ds.attrs["units"] = "m"

        cspm = h5_out.create_group("CSPM")
        abs_ds = cspm.create_dataset("absolute_positions", data=absolute_positions)
        abs_ds.attrs["units"] = "m"

        dc = h5_out.create_group("DC")
        ds = dc.create_dataset("a_scans", data=np.asarray(data.a_scans, dtype=np.float32))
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
