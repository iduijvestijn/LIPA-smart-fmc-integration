
# %% Import libraries
import matplotlib.pyplot as plt
import numpy as np
import h5py
from scipy.signal import hilbert, find_peaks
from scipy.signal.windows import hann
from pathlib import Path
from data_io.lussm_dataset import LUSSMDataset

# %% Load data
folder = r'C:\Users\W\Desktop\MASTERRRRRRR\AA THESIS\data\LU_data\20261029\data'
dataset = LUSSMDataset(folder)
dataset_number = 76
data = dataset.data['Time'][dataset_number -1 ]



# %%Filtering in Freq domain:
# Hardware filter: 1MHz (under this not relyable capturing)
# Digital filter: 150% bandwidth of central frequency
# For waveform 19: 23ns  --> 
a_scan = data.time_data
spectrum = data.fft_data
t_array = data.t_array
f_array = data.f_array
nt = data.nt
nf = data.nf
# %% 3. Create the filter
 
f_low = 1.50e6
f_high = 10.0e6
order = 4
low_ratio = np.abs(f_array) / f_low
H_low = low_ratio ** (2 * order) / np.sqrt(1 + low_ratio ** (4 * order))
H_high = 1 / np.sqrt(1 + (np.abs(f_array) / f_high) ** (4 * order))
H = H_low * H_high

# 4. Filter the single A-scan
spectrum_filtered = spectrum * H
a_scan_filtered = np.fft.ifft(np.fft.ifftshift(spectrum_filtered), n=nf)

spectrum_removed = spectrum - spectrum_filtered
a_scan_removed = np.fft.ifft(np.fft.ifftshift(spectrum_removed), n=nf)

# Compute the analytic signal over measured samples, excluding FFT zero-padding
analytic_a_scan = hilbert(np.real(a_scan_filtered[:nt]))
a_scan_envelope = np.abs(analytic_a_scan)

# %% Triple plot (Spectrum, A-scan, Envelope)
plt.figure(1, figsize=(10, 8))
plt.clf()

plt.subplot(311)
plt.plot(f_array, np.abs(spectrum), color='C0', alpha=0.5, label='spectrum')
plt.plot(f_array, np.abs(spectrum_filtered), color='C1', label='filtered spectrum')
plt.plot(f_array, np.abs(spectrum_removed), color='C2', alpha=0.5, label='removed spectrum')
plt.plot(f_array, H, color='k', alpha=0.5, label='filter')
plt.vlines(1e6, -1, 1, color='k', ls='--', alpha=0.5, label='hardware filter')

plt.xlim(0.0, 12e6)
plt.ylim(0.0, 1)
plt.gca().ticklabel_format(axis='x', style='sci', scilimits=(6, 6))
plt.legend(loc='upper right', ncols=2)

plt.subplot(312)
plt.plot(t_array, a_scan, color='C0', alpha=0.5, label='a-scan')
plt.plot(t_array, np.real(a_scan_filtered[:nt]), color='C1', label='a-scan filtered')
plt.plot(t_array, np.real(a_scan_removed[:nt])  -0.001, color='C2', alpha=0.5, label='a-scan removed')

plt.gca().ticklabel_format(axis='x', style='sci', scilimits=(-6, -6))
plt.legend(loc='upper right')

plt.subplot(313)
plt.plot(t_array, a_scan_envelope[:nt], color='C0', label='envelope')
plt.plot(t_array, np.real(a_scan_filtered[:nt]), color='C1', alpha=0.5, label='a-scan filtered')

plt.gca().ticklabel_format(axis='x', style='sci', scilimits=(-6, -6))
plt.legend(loc='upper right')

plt.suptitle(data.filename)
plt.tight_layout()
plt.show()


# %% Repeated cycle detection
# Find the repeated surface-wave peaks in the envelope, then place each cycle boundary at the steepest rising slope just before a peak.

f_sampling = data.sampling_frequency
amplitude_envelope = a_scan_envelope

# Keep the strong surface-wave peaks and skip smaller echoes within each cycle.
peak_threshold = 0.9 * np.max(amplitude_envelope)
minimum_peak_spacing = int(40e-6 * f_sampling)
peak_indices, _ = find_peaks(
    amplitude_envelope,
    height=peak_threshold,
    prominence=peak_threshold,
    distance=minimum_peak_spacing,
)
if len(peak_indices) < 2:
    raise ValueError("Could not find two repeated surface-wave peaks to define a cycle.")

# Use the strongest rising slope immediately before each peak as the trigger.
envelope_slope = np.gradient(amplitude_envelope, t_array)
rise_window = int(2e-6 * f_sampling)
start_indices = []
for peak_index in peak_indices:
    rise_start = max(0, peak_index - rise_window)
    start_indices.append(
        rise_start + np.argmax(envelope_slope[rise_start : peak_index + 1])
    )
start_indices = np.asarray(start_indices)

# Slice one measured cycle, from the first trigger to the next one.
cycle_start = start_indices[0]
cycle_end = start_indices[1]
single_cycle_time = t_array[cycle_start:cycle_end] - t_array[cycle_start]
single_cycle_signal = np.real(a_scan_filtered[cycle_start:cycle_end])
single_cycle_envelope = amplitude_envelope[cycle_start:cycle_end]
cycle_duration = t_array[cycle_end] - t_array[cycle_start]

# Find all peaks above 0.6 * max amplitude
lower_threshold = 0.5 * np.max(amplitude_envelope)
all_peak_indices, _ = find_peaks(amplitude_envelope, height=lower_threshold)
peak_timestamps = t_array[all_peak_indices] * 1e6

print(f"Cycle starts at {t_array[cycle_start] * 1e6:.3f} us")
print(f"Cycle duration: {cycle_duration * 1e6:.3f} us")
print(f"Repeated peak spacings (us): {np.diff(t_array[start_indices]) * 1e6}")
print(f"Peak timestamps > 0.6 max (us): {np.round(peak_timestamps, 3)}")
plt.figure(figsize=(10, 4))
plt.plot(single_cycle_time * 1e6, single_cycle_signal, label="Filtered A-scan")
plt.plot(single_cycle_time * 1e6, single_cycle_envelope, label="Envelope")
plt.xlabel("Time from cycle start (us)")
plt.ylabel("Amplitude (V)")
plt.title("One measurement cycle")
plt.legend()
plt.tight_layout()


# %% Define windowing function for subsections of A-scan
# First we need to apply a windowing function to the A-scan to avoid spectral leakage. We use a Hanning window.
def get_local_spectrum(t_array, signal_array, t_start, t_end):
    # 1. Ensure signal length matches time array length (fixes the 65536 vs 32750 issue)
    nt = len(t_array)
    sig_matched = signal_array[:nt]
    
    # 2. Chop the time and signal arrays
    mask = (t_array >= t_start) & (t_array <= t_end)
    t_chop = t_array[mask]
    sig_chop = sig_matched[mask]
    
    if len(t_chop) == 0:
        raise ValueError("Time window is empty. Check t_start and t_end values.")

    # 3. Apply a Hanning window to prevent spectral leakage at the cut edges
    window = hann(len(sig_chop))
    sig_windowed = sig_chop * window
    
    # 4. Compute FFT safely using rfft (automatically returns only positive frequencies)
    pad_length = 16384
    dt = t_array[1] - t_array[0]
    spectrum_pos = np.abs(np.fft.rfft(sig_windowed))
    f_pos = np.fft.rfftfreq(len(sig_windowed), d=dt)
    
    return t_chop, sig_chop, f_pos, spectrum_pos
# %% Localized Frequency Analysis (S-Wave vs SAW)
# Define timestamps
t_start_saw = 5.86e-6
t_end_saw   = 7.9e-6

t_start_swave = 8.86e-6
t_end_swave   = 10e-6

# Extract spectra (pass np.real() to discard any imaginary artifacts from ifft)
t_saw, sig_saw, f_saw, spec_saw = get_local_spectrum(
    t_array, np.real(a_scan_filtered), t_start_saw, t_end_saw
)

t_swave, sig_swave, f_swave, spec_swave = get_local_spectrum(
    t_array, np.real(a_scan_filtered), t_start_swave, t_end_swave
)

# %% Plotting the comparison of spectra for SAW and S-Wave
# Normalize the spectra for comparison
spec_saw_norm = spec_saw  / np.max(spec_saw)
spec_swave_norm = spec_swave / np.max(spec_swave)
plt.figure(figsize=(12, 5))

plt.subplot(121)
plt.plot(t_saw * 1e6, sig_saw, label="SAW", color='C3')
plt.plot(t_swave * 1e6, sig_swave, label="S-Wave", color='C0')
plt.xlabel("Time (us)")
plt.ylabel("Amplitude (V)")
plt.title("Time Signals")
plt.legend()

# Subplot 2: The Frequency Spectra
plt.subplot(122)
plt.plot(f_saw / 1e6, spec_saw*5, label="SAW Spectrum", color='C3')
plt.plot(f_swave / 1e6, spec_swave*5, label="S-Wave Spectrum", color='C0')
plt.plot(f_saw / 1e6, spec_saw_norm, label="Normalized SAW Spectrum", color='C3', linestyle=':')
plt.plot(f_swave / 1e6, spec_swave_norm, label="Normalized S-Wave Spectrum", color='C0', linestyle=':')

plt.xlim(0, 6) # Look at 0 to 6 MHz
plt.xlabel("Frequency (MHz)")
plt.ylabel("Normalized Magnitude")
plt.title("Frequency Spectra")
plt.legend()

plt.tight_layout()
plt.show()
central_f_saw = f_saw[np.argmax(spec_saw)] / 1e6
central_f_swave = f_swave[np.argmax(spec_swave)] / 1e6
print(f"SAW Central Frequency: {central_f_saw:.3f} MHz")
print(f"S-Wave Central Frequency: {central_f_swave:.3f} MHz")
# %%
