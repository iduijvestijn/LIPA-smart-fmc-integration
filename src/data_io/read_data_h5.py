"""Compatibility wrapper exposing LipaDataset and load_lipa_data."""

from pathlib import Path
import matplotlib.pyplot as plt

from data_io.load_data_h5 import LipaDataset, load_lipa_data

__all__ = ["LipaDataset", "load_lipa_data"]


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
    data = LipaDataset.from_h5(path_to_h5_file)

    plt.plot(data.time, data.b_scan[0])
    plt.title(f"A-Scan at {data.positions[0]:.6f} m ({data.material})")
    plt.xlabel("Time (s)")
    plt.ylabel("Voltage (V)")
    plt.show()
