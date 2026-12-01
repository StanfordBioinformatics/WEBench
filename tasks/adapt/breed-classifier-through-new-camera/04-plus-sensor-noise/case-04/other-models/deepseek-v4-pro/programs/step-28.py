# WHY: Compute blur kernel statistics.
import numpy as np
h = np.array([3.29842530e-07, 5.21510974e-05, 2.67647495e-03, 4.45867533e-02,
 2.41096801e-01, 4.23174979e-01, 2.41096801e-01, 4.45867533e-02,
 2.67647495e-03, 5.21510974e-05, 3.29842530e-07])
offsets = np.arange(-5, 6)
var = np.sum(h * offsets**2)
print("Variance:", var, "Std:", np.sqrt(var))
# Frequency response
H = np.fft.fft(h, n=1024)
freqs = np.fft.fftfreq(1024)
# Find -3dB point
H_mag = np.abs(H)
half_max = H_mag[0] / np.sqrt(2)
idx = np.where(H_mag < half_max)[0][0]
print("Cutoff frequency (normalized):", freqs[idx])
