# WHY: Compute spatial frequency content of linear filters to differentiate breeds within groups.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64

def fft_ratio(f, cutoff=8):
    # f: (3,64,64)
    f_fft = np.fft.fft2(f, axes=(1,2))
    f_fft_shift = np.fft.fftshift(f_fft, axes=(1,2))
    magnitude = np.abs(f_fft_shift)
    # Sum over channels
    mag_sum = magnitude.sum(axis=0)  # (64,64)
    total = mag_sum.sum()
    # High-frequency: outside a center square of size (64-2*cutoff)^2
    center = mag_sum[cutoff:-cutoff, cutoff:-cutoff].sum()
    high = total - center
    return high / total if total > 0 else 0

for u in range(12):
    ratio = fft_ratio(filters[u], cutoff=16)  # keep center 32x32
    print(f"Unit {u}: high-freq ratio = {ratio:.4f}")

# Also compute the mean color vector (R,G,B) of the filter
for u in range(12):
    mean_col = filters[u].mean(axis=(1,2))
    print(f"Unit {u}: mean color = ({mean_col[0]:.4f}, {mean_col[1]:.4f}, {mean_col[2]:.4f})")
