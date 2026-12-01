# WHY: Analyze spatial and color properties of linear filters to infer breed characteristics.
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64

# For each unit, compute the center of mass of the absolute filter in spatial dimensions.
for u in range(12):
    f = filters[u]  # 3,64,64
    abs_f = np.abs(f).sum(axis=0)  # sum over channels, now (64,64)
    total = abs_f.sum()
    if total > 0:
        yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
        com_y = (yy * abs_f).sum() / total
        com_x = (xx * abs_f).sum() / total
    else:
        com_y, com_x = 0, 0
    # also compute color ratios: mean per channel of positive parts?
    pos = np.maximum(f, 0).sum(axis=(1,2))
    neg = np.maximum(-f, 0).sum(axis=(1,2))
    print(f"Unit {u}: COM=({com_y:.1f},{com_x:.1f}), pos R={pos[0]:.2f} G={pos[1]:.2f} B={pos[2]:.2f}, neg R={neg[0]:.2f} G={neg[1]:.2f} B={neg[2]:.2f}")

# Also compute similarity between filters within each group
groups = {
    'A': [0,3,4],
    'B': [1,2,7],
    'C': [9,10,11],
    'D': [5,6,8]
}
for gname, units in groups.items():
    print(f"\nGroup {gname}:")
    for i in range(len(units)):
        for j in range(i+1, len(units)):
            u1, u2 = units[i], units[j]
            diff = filters[u1] - filters[u2]
            diff_norm = np.linalg.norm(diff)
            print(f"  diff {u1}-{u2}: norm={diff_norm:.4f}, color diff mean R={diff.mean(axis=(1,2))[0]:.4f} G={diff.mean(axis=(1,2))[1]:.4f} B={diff.mean(axis=(1,2))[2]:.4f}")
