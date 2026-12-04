"""B-scan gating, interactive SAW attenuation, and S-wave directivity analysis (v3.0 SI)."""

from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.widgets import Slider
import numpy as np
from scipy.signal import butter, filtfilt, hilbert

from data_io.load_data_h5 import load_lipa_data


thesis_root = Path(__file__).resolve().parents[4]
data_path = (
    thesis_root
    / "data"
    / "LIPA_data"
    / "20261130"
    / "steel_sample_20261130_combined.h5"
)

dataset = load_lipa_data(data_path)
positions = np.asarray(dataset["positions"], dtype=float)                    # m
abs_positions = np.asarray(dataset.get("abs_positions", positions), dtype=float)  # m
time_axis = np.asarray(dataset["time"], dtype=float)                         # s

if "avg" in dataset:
    b_scan_avg = np.asarray(dataset["avg"], dtype=float)
elif "semi_raw" in dataset:
    b_scan_avg = np.mean(np.asarray(dataset["semi_raw"], dtype=float), axis=1)
else:
    raise KeyError("Expected 'avg' or 'semi_raw' data cube in dataset.")

if b_scan_avg.shape != (abs_positions.size, time_axis.size):
    raise ValueError(
        "Expected the averaged A-scans to have shape "
        f"({abs_positions.size}, {time_axis.size}), got {b_scan_avg.shape}."
    )
if abs_positions.size < 2 or time_axis.size < 3:
    raise ValueError("The HDF5 dataset has too few scans or time samples.")

pos_diffs = np.diff(abs_positions)
positive_diffs = pos_diffs[pos_diffs > 0]
dx = float(np.min(positive_diffs)) if positive_diffs.size > 0 else 1e-3      # m
dt = float(time_axis[1] - time_axis[0])                                      # s
fs = 1.0 / dt                                                                # Hz

# Select Processing Mode: 'avg', 'filt', 'env'
plot_mode = 'env'

if plot_mode == 'avg':
    b_scan_plot = b_scan_avg
elif plot_mode == 'filt':
    f_low, f_high = 1.0e6, 10.0e6                                            # Hz
    nyq = 0.5 * fs
    b, a = butter(4, [f_low / nyq, f_high / nyq], btype='band')
    b_scan_plot = filtfilt(b, a, b_scan_avg, axis=1)
elif plot_mode == 'env':
    f_low, f_high = 1.0e6, 10.0e6                                            # Hz
    nyq = 0.5 * fs
    b, a = butter(4, [f_low / nyq, f_high / nyq], btype='band')
    b_scan_filtered = filtfilt(b, a, b_scan_avg, axis=1)
    b_scan_plot = np.abs(hilbert(b_scan_filtered, axis=1))
else:
    raise ValueError(f"Unsupported plot_mode: {plot_mode!r}")

# =============================================================================
# 1. AUTOMATIC SAW GATE (Max at first & last absolute position)
# =============================================================================
gate_width = 0.8e-6   # s
min_saw_time = 0.5e-6 # s (ignore early trigger cross-talk)
saw_scale = 0.2       # Amplitude scaling factor for plotting SAW alongside S-wave

valid_t_mask = time_axis > min_saw_time
valid_times = time_axis[valid_t_mask]

t_saw_first = valid_times[np.argmax(np.abs(b_scan_plot[0, valid_t_mask]))]
t_saw_last = valid_times[np.argmax(np.abs(b_scan_plot[-1, valid_t_mask]))]

saw_slope, saw_intercept = np.polyfit(
    [abs_positions[0], abs_positions[-1]],
    [t_saw_first, t_saw_last],
    1,
)
v_saw_meas = 1.0 / saw_slope                                                 # m/s

# =============================================================================
# 2. MANUAL S-WAVE & P-WAVE GATES (SI: m, s)
# =============================================================================
s_reference_positions = np.array([15.0e-3, 34.0e-3, 42.0e-3])                # m
s_reference_times = np.array([13.3e-6, 16.2e-6, 17.3e-6])                    # s

s_slope, s_intercept = np.polyfit(s_reference_positions, s_reference_times, 1)
v_s_apparent = 1.0 / s_slope                                                 # m/s

p_reference_positions = np.array([18.6e-3, 23.0e-3, 33.6e-3])                # m
p_reference_times = np.array([11.0e-6, 11.3e-6, 12.6e-6])                    # s

p_slope, p_intercept = np.polyfit(p_reference_positions, p_reference_times, 1)
v_p_apparent = 1.0 / p_slope                                                 # m/s

print("\n--- WAVE GATE VELOCITY CHECK (SI) ---")
print(f"SAW Auto-Fit -> Slope: {saw_slope:.4e} s/m | Velocity: {v_saw_meas:.0f} m/s")
print(f"S-Wave Pick  -> Slope: {s_slope:.4e} s/m | Apparent Velocity: {v_s_apparent:.0f} m/s")
print(f"P-Wave Pick  -> Slope: {p_slope:.4e} s/m | Apparent Velocity: {v_p_apparent:.0f} m/s")

# =============================================================================
# 3. GATE EXTRACTION
# =============================================================================
saw_peak_amplitudes = []
t_saw_centers = []

s_peak_amplitudes = []
s_t_centers = []

p_peak_amplitudes = []
p_t_centers = []

for i, pos in enumerate(abs_positions):
    # SAW gate extraction
    t_saw_c = saw_slope * pos + saw_intercept
    t_saw_centers.append(t_saw_c)
    saw_mask = (time_axis >= (t_saw_c - gate_width / 2)) & (time_axis <= (t_saw_c + gate_width / 2))
    saw_peak_amplitudes.append(np.max(b_scan_plot[i, saw_mask]) if np.any(saw_mask) else 0.0)

    # S-wave gate extraction
    t_s_c = s_slope * pos + s_intercept
    s_t_centers.append(t_s_c)
    s_mask = (time_axis >= (t_s_c - gate_width / 2)) & (time_axis <= (t_s_c + gate_width / 2))
    s_peak_amplitudes.append(np.max(b_scan_plot[i, s_mask]) if np.any(s_mask) else 0.0)

    # P-wave gate extraction
    t_p_c = p_slope * pos + p_intercept
    p_t_centers.append(t_p_c)
    p_mask = (time_axis >= (t_p_c - gate_width / 2)) & (time_axis <= (t_p_c + gate_width / 2))
    p_peak_amplitudes.append(np.max(b_scan_plot[i, p_mask]) if np.any(p_mask) else 0.0)

saw_peak_amplitudes = np.array(saw_peak_amplitudes)
t_saw_centers = np.array(t_saw_centers)

s_peak_amplitudes = np.array(s_peak_amplitudes)
s_t_centers = np.array(s_t_centers)

p_peak_amplitudes = np.array(p_peak_amplitudes)
p_t_centers = np.array(p_t_centers)

# =============================================================================
# 4. ANGLE CONVERSION (20 mm Steel Sample)
# =============================================================================
sample_thickness = 20.0e-3                                                   # m
angles = np.arctan(abs_positions / (2 * sample_thickness))                   # rad
angles_deg = np.degrees(angles)

# =============================================================================
# 5. PLOTTING (All figures created before a single plt.show() at the end)
# =============================================================================
# Figure 1: Interactive B-scan with SAW amplitude thresholding and vmax slider
saw_gate_width = 3.0e-6                                                      # s
t_saw_line = saw_slope * abs_positions + saw_intercept

saw_gate_mask = (
    np.abs(time_axis[None, :] - t_saw_line[:, None]) <= (saw_gate_width / 2.0)
)

init_saw_scale = 0.2      # Attenuate SAW gate amplitude (e.g., 0.1 to 0.2)
init_vmax_factor = 0.3    # Fraction of np.max(b_scan_plot) for vmax (0.1 to 0.7)


def apply_saw_threshold(base_scan, scale):
    out = base_scan.copy()
    out[saw_gate_mask] *= scale
    return out


b_scan_display = apply_saw_threshold(b_scan_plot, init_saw_scale)
b_scan_max = np.max(b_scan_plot)

fig1, ax_plain = plt.subplots(figsize=(9, 9))
plt.subplots_adjust(bottom=0.22)  # Leave room at the bottom for two sliders

im_plain = ax_plain.imshow(
    b_scan_display.T,
    extent=(
        abs_positions.min() - dx / 2,
        abs_positions.max() + dx / 2,
        time_axis[-1],
        time_axis[0],
    ),
    cmap='seismic',
    aspect='auto',
    interpolation='nearest',
    vmax=b_scan_max * init_vmax_factor,
)
ax_plain.set_xlabel("Absolute Position (m)")
ax_plain.set_ylabel("Time (s)")
ax_plain.set_title("B-Scan (SAW Thresholded)")
ax_plain.ticklabel_format(axis='y', style='sci', scilimits=(-6, -6))

ax_saw_slider = plt.axes([0.20, 0.10, 0.65, 0.03])
ax_vmax_slider = plt.axes([0.20, 0.04, 0.65, 0.03])

saw_slider = Slider(
    ax=ax_saw_slider,
    label="SAW Gate Scale",
    valmin=0.0,
    valmax=1.0,
    valinit=init_saw_scale,
    valstep=0.01,
)

vmax_slider = Slider(
    ax=ax_vmax_slider,
    label="vmax × max(scan)",
    valmin=0.1,
    valmax=0.7,
    valinit=init_vmax_factor,
    valstep=0.01,
)


def update_plot(val):
    updated_scan = apply_saw_threshold(b_scan_plot, saw_slider.val)
    im_plain.set_data(updated_scan.T)
    im_plain.set_clim(vmax=b_scan_max * vmax_slider.val)
    fig1.canvas.draw_idle()


saw_slider.on_changed(update_plot)
vmax_slider.on_changed(update_plot)

# Figure 2: B-scan with SAW, S-wave, and P-wave gates + amplitudes
fig2, (ax1, ax2) = plt.subplots(2, 1, figsize=(9, 9), height_ratios=[2, 1], sharex=True)

ax1.imshow(
    b_scan_plot.T,
    extent=(
        abs_positions.min() - dx / 2,
        abs_positions.max() + dx / 2,
        time_axis[-1],
        time_axis[0],
    ),
    cmap='viridis',
    aspect='auto',
    vmax=np.max(b_scan_plot) * 0.3,
)

# Overlay SAW Gate (green)
ax1.plot(abs_positions, t_saw_centers, 'g--', alpha=0.5, label='SAW Gate')
ax1.fill_between(
    abs_positions,
    t_saw_centers - gate_width / 2,
    t_saw_centers + gate_width / 2,
    color='green',
    alpha=0.2,
    label=f'SAW {gate_width:.1e} s Gate',
)

# Overlay S-Wave Gate (red)
ax1.plot(abs_positions, s_t_centers, 'r--', alpha=0.5, label='S-Wave Gate')
ax1.fill_between(
    abs_positions,
    s_t_centers - gate_width / 2,
    s_t_centers + gate_width / 2,
    color='red',
    alpha=0.2,
    label=f'S-Wave {gate_width:.1e} s Gate',
)

# Overlay P-Wave Gate (blue)
ax1.plot(abs_positions, p_t_centers, 'b--', alpha=0.5, label='P-Wave Gate')
ax1.fill_between(
    abs_positions,
    p_t_centers - gate_width / 2,
    p_t_centers + gate_width / 2,
    color='blue',
    alpha=0.2,
    label=f'P-Wave {gate_width:.1e} s Gate',
)

ax1.set_title("B-Scan with SAW, S & P-Wave Gates")
ax1.set_ylabel("Time (s)")
ax1.ticklabel_format(axis='y', style='sci', scilimits=(-6, -6))
ax1.legend(loc='upper right')

t_view_margin = 3.0e-6                                                       # s
t_min_view = min(np.min(t_saw_centers), np.min(s_t_centers), np.min(p_t_centers)) - t_view_margin
t_max_view = max(np.max(t_saw_centers), np.max(s_t_centers), np.max(p_t_centers)) + t_view_margin
ax1.set_ylim(t_max_view, t_min_view)

# Bottom Plot: Peak amplitudes vs. absolute lateral positions
ax2.plot(abs_positions, s_peak_amplitudes, marker='o', linestyle='-', color='r', linewidth=1.5, label='S-Wave Peak')
ax2.plot(abs_positions, p_peak_amplitudes, marker='o', linestyle='-', color='blue', linewidth=1.5, label='P-Wave Peak')
ax2.plot(
    abs_positions,
    saw_peak_amplitudes * saw_scale,
    marker='s',
    linestyle='-',
    color='g',
    linewidth=1.5,
    label=f'SAW Peak (×{saw_scale})',
)
ax2.set_xlabel("Absolute Position (m)")
ax2.set_ylabel("Peak Amplitude (V)")
ax2.legend(loc='upper right')
ax2.grid(True)
fig2.tight_layout()

# Figure 3: Directivity Plots (Cartesian & Polar)
peak_min = np.min(s_peak_amplitudes)
peak_max = np.max(s_peak_amplitudes)
if peak_max > peak_min:
    s_peak_amplitudes_norm = (s_peak_amplitudes - peak_min) / (peak_max - peak_min)
else:
    s_peak_amplitudes_norm = s_peak_amplitudes

# Theoretical Directivities for Transverse (SV) Waves in Steel (m/s)
v_long = 5900.0
v_shear = 3230.0
k = v_long / v_shear

theta_theory_deg = np.linspace(0, 90, 300)
theta_theory = np.radians(theta_theory_deg)
sin_t = np.sin(theta_theory)
cos_t = np.cos(theta_theory)

root_term = np.sqrt(1 - (k * sin_t) ** 2 + 0j)
rayleigh_denom = (1 - 2 * sin_t ** 2) ** 2 + 4 * sin_t ** 2 * cos_t * root_term

# 1. Thermoelastic Generation Directivity (g_T)
D_gen_S = np.abs((np.sin(2 * theta_theory) * np.cos(2 * theta_theory)) / rayleigh_denom)
D_gen_S_norm = D_gen_S / np.max(D_gen_S)

# 2. Out-of-Plane Receiver Sensitivity (D_T)
D_det_S = np.abs((np.sin(2 * theta_theory) * root_term) / rayleigh_denom)
D_det_S_norm = D_det_S / np.max(D_det_S)

# 3. Expected Measurement (Total System = Generation * Receiver Sensitivity)
D_total_S = D_gen_S_norm * D_det_S_norm
D_total_S_norm = D_total_S / np.max(D_total_S)

fig3 = plt.figure(figsize=(13, 5))

# Left Plot: Cartesian Directivity
ax3 = fig3.add_subplot(1, 2, 1)
ax3.plot(angles_deg, s_peak_amplitudes_norm, marker='o', linestyle='-', color='b', linewidth=1.5, label='Experimental')
ax3.plot(theta_theory_deg, D_gen_S_norm, linestyle='--', color='r', linewidth=1, label='Theory: Generation ($g_T$)')
ax3.plot(theta_theory_deg, D_det_S_norm, linestyle='--', color='g', linewidth=1, label='Theory: Receiver Sensitivity ($D_T$)')
ax3.plot(theta_theory_deg, D_total_S_norm, linestyle='--', color='k', linewidth=1, label='Theory: Expected ($g_T \\times D_T$)')
ax3.set_title("S-Wave Directivity vs. Angle")
ax3.set_xlabel("Internal Angle (Degrees)")
ax3.set_ylabel("Normalized Amplitude")
ax3.legend(loc='upper right')
ax3.grid(True)

# Right Plot: Polar (Circular) Directivity
ax4 = fig3.add_subplot(1, 2, 2, projection='polar')
ax4.plot(angles, s_peak_amplitudes_norm, marker='o', linestyle='-', color='b', linewidth=1.5, label='Experimental')

theta_theory_polar = np.concatenate((-theta_theory[::-1], theta_theory))
D_gen_polar = np.concatenate((D_gen_S_norm[::-1], D_gen_S_norm))
D_det_polar = np.concatenate((D_det_S_norm[::-1], D_det_S_norm))
D_total_polar = np.concatenate((D_total_S_norm[::-1], D_total_S_norm))

ax4.plot(theta_theory_polar, D_gen_polar, linestyle='--', color='r', linewidth=1, label='Generation ($g_T$)')
ax4.plot(theta_theory_polar, D_det_polar, linestyle='--', color='g', linewidth=1, label='Receiver ($D_T$)')
ax4.plot(theta_theory_polar, D_total_polar, linestyle='--', color='k', linewidth=1.5, label='Total ($g_T \\times D_T$)')

ax4.set_title("S-Wave Polar Directivity", pad=15)
ax4.set_theta_zero_location("S")
ax4.set_thetamin(-90)
ax4.set_thetamax(90)
ax4.legend(loc='upper right', bbox_to_anchor=(1.25, 1.1))

fig3.tight_layout()
plt.show(block=False)
input("Press Enter in terminal to close all plots and exit...")
plt.close('all')
