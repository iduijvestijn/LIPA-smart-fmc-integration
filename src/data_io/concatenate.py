"""Concatenate multiple LIPA-IO HDF5 files into a sorted v3.0 SI HDF5 file."""

from pathlib import Path
from typing import Sequence, Union

import h5py
import numpy as np

from data_io.load_data_h5 import load_lipa_data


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

    abs_pos_list: list[np.ndarray] = []
    dc_lists: dict[str, list[np.ndarray]] = {}
    time_ref: np.ndarray | None = None
    merged_mtd: dict = {}

    cube_key_map = (
        ("raw", "a_scan_raw"),
        ("semi_raw", "a_scan_semi_raw"),
        ("avg", "a_scan_avg"),
    )

    for idx, path in enumerate(paths):
        dataset = load_lipa_data(path)
        if "abs_positions" not in dataset:
            raise KeyError(
                f"File {path.name} does not contain CSPM absolute positions. "
                "Run data_io/cpsm_conversion.py first."
            )

        time_axis = dataset["time"]
        if time_ref is None:
            time_ref = time_axis
            merged_mtd = dict(dataset["metadata"])
        elif time_axis.shape != time_ref.shape or not np.allclose(
            time_axis, time_ref, rtol=1e-6, atol=1e-12
        ):
            raise ValueError(f"Time axis mismatch in {path.name}.")

        abs_pos_list.append(dataset["abs_positions"])

        if idx == 0:
            for key, dc_name in cube_key_map:
                if key in dataset:
                    dc_lists[dc_name] = [dataset[key]]
        else:
            for key, dc_name in cube_key_map:
                if dc_name in dc_lists:
                    if key in dataset:
                        dc_lists[dc_name].append(dataset[key])
                    else:
                        dc_lists.pop(dc_name)

    abs_positions = np.concatenate(abs_pos_list, axis=0)
    sort_idx = np.argsort(abs_positions)
    abs_positions = abs_positions[sort_idx]

    dc_datasets = {
        dc_name: np.concatenate(arrays, axis=0)[sort_idx]
        for dc_name, arrays in dc_lists.items()
    }

    with h5py.File(str(output_path), "w") as h5_out:
        mtd = h5_out.create_group("MTD")
        for attr_key, attr_val in merged_mtd.items():
            mtd.attrs[attr_key] = attr_val
        mtd.attrs["version"] = "3.0"
        mtd.attrs["units_standard"] = "SI"
        mtd.attrs["number_of_positions"] = int(abs_positions.size)
        mtd.attrs["merged_files"] = ", ".join(p.name for p in paths)

        spm = h5_out.create_group("SPM")
        time_ds = spm.create_dataset("time_axis", data=time_ref)
        time_ds.attrs["units"] = "s"

        cspm = h5_out.create_group("CSPM")
        abs_ds = cspm.create_dataset("absolute_positions", data=abs_positions)
        abs_ds.attrs["units"] = "m"

        dc = h5_out.create_group("DC")
        for dc_name, data_array in dc_datasets.items():
            ds = dc.create_dataset(dc_name, data=data_array)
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
