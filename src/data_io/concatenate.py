"""Concatenate multiple CSPM-calibrated LIPA-IO HDF5 files into a sorted v3.0 SI file."""

from pathlib import Path
from typing import Sequence, Union

import h5py
import numpy as np

from data_io.load_data_h5 import LipaDataset


def concatenate_lipa_files(
    file_paths: Sequence[Union[str, Path]],
    output_file: Union[str, Path],
) -> Path:
    """Load CSPM-calibrated HDF5 files, sort by ascending absolute position (m), and save v3.0 SI file."""
    paths = [Path(p) for p in file_paths]
    if len(paths) < 2:
        raise ValueError("Provide at least two HDF5 files to concatenate.")

    output_path = Path(output_file)
    for path in paths:
        if output_path.resolve() == path.resolve():
            raise ValueError("output_file must not overwrite one of the input files.")

    datasets = [LipaDataset.from_h5(p) for p in paths]
    time_ref = datasets[0].time
    n_stored_ref = datasets[0].n_stored

    for path, ds in zip(paths, datasets):
        if not ds.has_cspm:
            raise KeyError(
                f"File {path.name} does not contain CSPM absolute positions. "
                "Run data_io/cpsm_conversion.py first."
            )
        if ds.time.shape != time_ref.shape or not np.allclose(
            ds.time, time_ref, rtol=1e-6, atol=1e-12
        ):
            raise ValueError(f"Time axis mismatch in {path.name}.")
        if ds.n_stored != n_stored_ref:
            raise ValueError(
                f"Stored acquisition block count mismatch in {path.name}: "
                f"expected {n_stored_ref}, got {ds.n_stored}."
            )

    abs_positions = np.concatenate([ds.abs_positions for ds in datasets], axis=0)
    sort_idx = np.argsort(abs_positions)
    abs_positions = abs_positions[sort_idx]

    a_scans = np.concatenate([ds.a_scans for ds in datasets], axis=0)[sort_idx]
    tx_positions = (
        np.concatenate([ds.tx_positions for ds in datasets], axis=0)[sort_idx]
        if all(ds.tx_positions is not None for ds in datasets)
        else None
    )

    with h5py.File(str(output_path), "w") as h5_out:
        mtd = h5_out.create_group("MTD")
        for key, val in datasets[0].metadata.items():
            mtd.attrs[key] = val
        mtd.attrs["version"] = "3.0"
        mtd.attrs["units_standard"] = "SI"
        mtd.attrs["number_of_positions"] = int(abs_positions.size)
        mtd.attrs["n_stored"] = int(a_scans.shape[1])
        mtd.attrs["merged_files"] = ", ".join(p.name for p in paths)

        spm = h5_out.create_group("SPM")
        time_ds = spm.create_dataset("time_axis", data=time_ref)
        time_ds.attrs["units"] = "s"
        if tx_positions is not None:
            tx_ds = spm.create_dataset("tx_positions", data=tx_positions)
            tx_ds.attrs["units"] = "m"

        cspm = h5_out.create_group("CSPM")
        abs_ds = cspm.create_dataset("absolute_positions", data=abs_positions)
        abs_ds.attrs["units"] = "m"

        dc = h5_out.create_group("DC")
        ds = dc.create_dataset("a_scans", data=np.asarray(a_scans, dtype=np.float32))
        ds.attrs["units"] = "V"

    print(f"Saved combined v3.0 SI file to: {output_path}")
    print(
        f"Total positions: {len(abs_positions)} | "
        f"Range: {abs_positions.min():.6f} m to {abs_positions.max():.6f} m"
    )
    return output_path


if __name__ == "__main__":
    thesis_root = Path(__file__).resolve().parents[4]
    data_dir = thesis_root / "data" / "LIPA_data" / "20261130"

    file_1 = data_dir / "steel_sample_20261130_165053_cspm.h5"
    file_2 = data_dir / "steel_sample_20261130_171712_cspm.h5"
    out_file = data_dir / "steel_sample_20261130_combined.h5"

    concatenate_lipa_files([file_1, file_2], out_file)
