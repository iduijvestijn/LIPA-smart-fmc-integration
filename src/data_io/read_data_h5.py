import h5py
import numpy as np
import matplotlib.pyplot as plt

def load_lipa_data(filepath):
    """Reads LIPA-IO compliant HDF5 files."""
    data = {}
    
    with h5py.File(filepath, "r") as h5f:
        # 1. Pull Metadata (MTD) instantly
        data["material"] = h5f["MTD"].attrs["sample_material"]
        data["laser_energy"] = h5f["MTD"].attrs["laser_energy_mj"]
        
        # 2. Pull Sequence Parameters (SPM) directly as arrays
        data["positions"] = h5f["SPM/scan_positions_mm"][:]
        data["time_us"] = h5f["SPM/time_axis_us"][:]
        
        # 3. Pull Data Cubes (DC)
        # Check what formats were actually saved
        available_formats = list(h5f["DC"].keys())
        print(f"Available data cubes: {available_formats}")
        
        if "a_scan_semi_raw" in available_formats:
            # Shape: (positions, semi_raw_blocks, time_samples)
            data["semi_raw"] = h5f["DC/a_scan_semi_raw"][:]
            
        if "a_scan_avg" in available_formats:
            # Shape: (positions, time_samples)
            data["avg"] = h5f["DC/a_scan_avg"][:]
            
    return data

# --- Example Usage ---
if __name__ == "__main__":
    # Load the data
    path_to_h5_file = r"C:\LIPA_Project\LIPA_Data\Results_preliminary\20261123\data_spm_20261123_120654.h5"  # Update with the correct path to your HDF5 file
    dataset = load_lipa_data(path_to_h5_file)

    # Plot the first averaged A-scan
    plt.plot(dataset["time_us"], dataset["avg"][0, :])
    plt.title(f"A-Scan at {dataset['positions'][0]} mm ({dataset['material']})")
    plt.xlabel("Time (µs)")
    plt.ylabel("Voltage (V)")
    plt.show()