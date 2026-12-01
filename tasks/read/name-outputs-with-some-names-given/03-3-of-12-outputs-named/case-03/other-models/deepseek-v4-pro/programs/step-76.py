# WHY: Compute spatial frequency profiles of the linearized sensitivity maps for each unit.
import numpy as np

sens = np.load('/work/sensitivities.npy').reshape(12, 3, 64, 64)
spatial = np.sum(np.abs(sens), axis=1)  # (12, 64, 64)

def radial_profile(img, center=(31.5,31.5)):
    y, x = np.indices(img.shape)
    r = np.sqrt((x - center[1])**2 + (y - center[0])**2)
    r = r.astype(int)
    tbin = np.bincount(r.ravel(), weights=img.ravel())
    nr = np.bincount(r.ravel())
    radial = tbin / (nr + 1e-10)
    return radial

for u in range(12):
    rp = radial_profile(spatial[u])
    low = np.sum(rp[:8])
    mid = np.sum(rp[8:16])
    high = np.sum(rp[16:])
    total = low+mid+high
    print(f"unit {u}: low={low/total:.3f}, mid={mid/total:.3f}, high={high/total:.3f}")
