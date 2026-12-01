# WHY: Compute spatial covariance of linear filter energy to determine orientation preference (round vs sleek).
import numpy as np

filters = np.load('/work/linear_filters.npy')  # 12,3,64,64

for u in range(12):
    f = filters[u]
    abs_f = np.abs(f).sum(axis=0)  # (64,64)
    total = abs_f.sum()
    if total == 0:
        continue
    yy, xx = np.meshgrid(np.arange(64), np.arange(64), indexing='ij')
    com_y = (yy * abs_f).sum() / total
    com_x = (xx * abs_f).sum() / total
    # central moments
    yy_c = yy - com_y
    xx_c = xx - com_x
    var_y = (yy_c**2 * abs_f).sum() / total
    var_x = (xx_c**2 * abs_f).sum() / total
    cov_xy = (yy_c * xx_c * abs_f).sum() / total
    # eccentricity (how elongated)
    trace = var_y + var_x
    det = var_y * var_x - cov_xy**2
    if trace > 0:
        eccentricity = np.sqrt(1 - 4 * det / trace**2)  # 0 = isotropic, 1 = line
    else:
        eccentricity = 0
    # aspect ratio approximation
    if var_x > 0:
        aspect = np.sqrt(var_y / var_x) if var_y > 0 else 0
    else:
        aspect = 0
    print(f"Unit {u}: com=({com_y:.1f},{com_x:.1f}), var_y={var_y:.1f}, var_x={var_x:.1f}, eccentricity={eccentricity:.3f}, aspect={aspect:.3f}")
