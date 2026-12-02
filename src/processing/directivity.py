from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import hilbert, butter, filtfilt
from data_io.load_data_h5 import load_lipa_data
from mpl_toolkits.axes_grid1.inset_locator import inset_axes

thesis_root = Path(__file__).resolve().parents[4]
data_dir = thesis_root / "data" / "LIPA_data" / "20261130"

data_paths = [
    data_dir / "steel_sample_20261130_165053.h5",
    data_dir / "steel_sample_20261130_171712.h5"
]

dataset = load_lipa_data(str(data_paths[1]))
positions_mm = np.asarray(dataset["positions"])
abs_positions_mm = np.asarray(dataset.get("abs_positions", positions_mm))
time_us = np.asarray(dataset["time_us"])
b_scan_avg = np.asarray(dataset["avg"])

dx = np.min(np.diff(positions_mm))
dt = (time_us[1] - time_us[0]) * 1e-6
fs = 1.0 / dt

#Filtering the b-scan (freq and hilbert)
b_scan_envelope = np.abs(hilbert(b_scan_avg, axis=1))

f_low, f_high = 1.0e6, 4.0e6
nyq = 0.5 * fs
b, a = butter(4, [f_low / nyq, f_high / nyq], btype='band')
b_scan_filtered = filtfilt(b, a, b_scan_avg, axis=1)

# Fit a straight line (t = m*x + c) to the user's reference points
v_shear = 3130
s_reference_positions_mm = np.array([6.0, 10.0])
s_reference_times_us = np.array([10.4, 11.1])
saw_reference_positions_mm = np.array([0, 6.0])
saw_reference_times_us = np.array([11, 11.43])
gate_us = 0.5
s_slope, s_intercept = np.polyfit(s_reference_positions_mm, s_reference_times_us, 1)
print(s_slope, s_intercept)
saw_slope, saw_intercept = np.polyfit(saw_reference_positions_mm, saw_reference_times_us, 1)
print(saw_slope, saw_intercept)

peak_amplitudes = []
t_centers = []

#b_scan_plot = b_scan_avg
#b_scan_plot = b_scan_filtered
b_scan_plot = b_scan_envelope
#Gate extraction
for i, pos in enumerate(positions_mm):
    t_center = s_slope * pos + s_intercept
    t_centers.append(t_center)
    
    # Create mask for the 1us time gate
    gate_mask = (time_us >= (t_center - gate_us/2)) & (time_us <= (t_center + gate_us/2))
    
    # Extract the maximum envelope amplitude inside the gate
    if np.any(gate_mask):
        peak = np.max(b_scan_plot[i, gate_mask])
    else:
        peak = 0.0
        
    peak_amplitudes.append(peak)

peak_amplitudes = np.array(peak_amplitudes)
t_centers = np.array(t_centers)
t_center_mid = np.mean(t_centers)

#Plot of B-scan with S-wave gate


fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 9), height_ratios=[2, 1])

# Top Plot: Filtered B-Scan
im1 = ax1.imshow(
    b_scan_plot.T, 
    extent=(positions_mm.min() - dx/2, positions_mm.max() + dx/2, time_us[-1], time_us[0]),
    cmap='seismic',
    aspect='auto',
    vmax=np.max(b_scan_plot) * 0.9  # Clip max to highlight weaker signals
)

ax1.plot(positions_mm, t_centers, 'r--', alpha=0.3, label=' Gate Center')
ax1.fill_between(
    positions_mm, 
    t_centers - gate_us/2, 
    t_centers + gate_us/2, 
    color='red', 
    alpha=0.2, 
    label='0.5µs Gate'
)

ax1.set_title(" B-Scan with S-Wave Gate")
ax1.set_ylabel("Time (µs)")
ax1.legend(loc='upper right')
#fig.colorbar(im1, ax=ax1, label="Envelope Amplitude (V)")
ax1.set_ylim(t_center_mid + 5.0, t_center_mid - 5.0)

# Bottom Plot: Peak amplitudes vs. lateral positions
ax2.plot(positions_mm, peak_amplitudes, marker='o', linestyle='-', color='b', linewidth=1.5)
ax2.set_xlabel("Position (mm)")
ax2.set_ylabel("S-Wave Peak Amplitude (V)")
#ax2.set_title("S-Wave Amplitude vs. Lateral Position")
ax2.grid(True)

plt.tight_layout()
plt.show()


#Transform the mm to angles 
# --- 5. ANGLE CONVERSION ---
v_saw_mm_us = 2.9  # Surface wave velocity (mm/µs) for Aluminum
Z_mm = 11.0        # Sample thickness
# Reference measurement
t_saw_at_6mm = 8.36  # µs
stage_pos_ref = 6.0  # mm

# 1. Calculate absolute distance of the reference point
x_abs_ref = t_saw_at_6mm * v_saw_mm_us

# 2. Find the constant offset between stage coordinates and absolute coordinates
stage_offset = x_abs_ref - stage_pos_ref

# 3. Convert the entire stage position array to absolute distances
positions_abs = positions_mm + stage_offset

# 4. Convert absolute distances to internal angles (Reflection Geometry)
angles_rad = np.arctan(positions_abs / (2 * Z_mm))
angles_deg = np.degrees(angles_rad)

# Normalize directivity pattern for plotting
peak_min = np.min(peak_amplitudes)
peak_max = np.max(peak_amplitudes)
if peak_max > peak_min:
    peak_amplitudes_norm = (peak_amplitudes - peak_min) / (peak_max - peak_min)
else:
    peak_amplitudes_norm = peak_amplitudes


#Theoretical directivvity for detector from Lukacs PhD thesis
# Using standard LIPA / interferometer equations from literature
v_long = 6320.0      # Longitudinal wave velocity for Aluminum (m/s)
v_shear_m_s = 3130.0 # Shear wave velocity (m/s)

theta_theory_deg = np.linspace(0, 90, 300)
theta_theory_rad = np.radians(theta_theory_deg)

k = v_long / v_shear_m_s
sin_t = np.sin(theta_theory_rad)
cos_t = np.cos(theta_theory_rad)
sin_t_p = k * sin_t

# Account for the critical angle mode conversion (evanescent P-waves)
cos_t_p = np.sqrt(np.clip(1 - sin_t_p**2, 0, None) + 0j)

# Formula for S-wave detection sensitivity (eq. 3.3 and 3.4 in Lukacs thesis)
numerator = 2 * cos_t * (2 * sin_t * cos_t)
denominator = k**2 * (1 - 2 * sin_t**2)**2 + (2 * sin_t * cos_t) * (2 * sin_t_p * cos_t_p)
D_theory = np.abs(numerator / denominator)

# Normalize the theoretical curve to match the 0-1 scale
D_theory_norm = D_theory / np.max(D_theory)

# --- 6. PLOTTING ---
fig = plt.figure(figsize=(12, 5))

# Left Plot: Cartesian Directivity
ax1 = fig.add_subplot(1, 2, 1)
ax1.plot(angles_deg, peak_amplitudes_norm, marker='o', linestyle='-', color='b', linewidth=1.5, label='Experimental')
ax1.plot(theta_theory_deg, D_theory_norm, linestyle='--', color='r', linewidth=2, label='Theoretical Sensitivity')
ax1.set_title("S-Wave Sensitivity vs. Angle")
ax1.set_xlabel("Internal Angle (Degrees)")
ax1.set_ylabel("Normalized Amplitude")
ax1.legend()
ax1.grid(True)

# Right Plot: Polar (Circular) Directivity
# Right Plot: Polar (Circular) Directivity
ax2 = fig.add_subplot(1, 2, 2, projection='polar')
ax2.plot(angles_rad, peak_amplitudes_norm, marker='o', linestyle='-', color='b', linewidth=1.5, label='Experimental')

# Mirror the theoretical curve to draw the full symmetrical shape on the polar plot
theta_theory_polar = np.concatenate((-theta_theory_rad[::-1], theta_theory_rad))
D_theory_polar = np.concatenate((D_theory_norm[::-1], D_theory_norm))
ax2.plot(theta_theory_polar, D_theory_polar, linestyle='--', color='r', linewidth=2, label='Theoretical Sensitivity')

ax2.set_title("S-Wave Polar Directivity", pad=15)
ax2.set_theta_zero_location("S") 
ax2.set_thetamin(-90)
ax2.set_thetamax(90)

plt.tight_layout()
plt.show()