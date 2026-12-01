# WHY: Analyze spatial energy distribution of linear filters to differentiate breeds within groups.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64

def spatial_stats(f):
    # f: (3,64,64)
    abs_f = np.abs(f).sum(axis=0)  # (64,64)
    total = abs_f.sum()
    if total == 0:
        return {}
    # quadrants
    top_left = abs_f[:32, :32].sum()
    top_right = abs_f[:32, 32:].sum()
    bottom_left = abs_f[32:, :32].sum()
    bottom_right = abs_f[32:, 32:].sum()
    center = abs_f[16:48, 16:48].sum()
    periphery = total - center
    # horizontal symmetry: difference between left and right
    left = abs_f[:, :32].sum()
    right = abs_f[:, 32:].sum()
    top = abs_f[:32, :].sum()
    bottom = abs_f[32:, :].sum()
    return {
        'top_ratio': top / total,
        'left_ratio': left / total,
        'center_ratio': center / total,
        'sym_h': (left - right) / total,
        'sym_v': (top - bottom) / total,
    }

for u in range(12):
    stats = spatial_stats(filters[u])
    print(f"Unit {u}: top={stats['top_ratio']:.3f}, left={stats['left_ratio']:.3f}, center={stats['center_ratio']:.3f}, sym_h={stats['sym_h']:.3f}, sym_v={stats['sym_v']:.3f}")
