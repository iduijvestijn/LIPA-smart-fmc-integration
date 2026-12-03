"""Compatibility wrapper exposing the SI-standardized HDF5 loader."""

from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

from data_io.load_data_h5 import load_lipa_data

__all__ = ["load_lipa_data"]


# --- Example Usage ---
if __name__ == "__main__":
    thesis_root = Path(__file__).resolve().parents[4]
    path_to_h5_file = (
        thesis_root
        / "data"
        / "LIPA_data"
        / "20261123"
        / "data_spm_20261123_120654.h5"
    )
    dataset = load_lipa_data(path_to_h5_file)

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
