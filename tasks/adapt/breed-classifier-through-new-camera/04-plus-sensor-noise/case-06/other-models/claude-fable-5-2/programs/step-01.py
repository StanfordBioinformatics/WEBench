# WHY: inspect the camera parameters and basic weight statistics (weights only, no network is run) to decide on the analytic inversion design
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=200)
try:
    keys = list(W.keys())
except Exception as ex:
    print("W access error", ex); keys = []
print(type(W), keys)
for k in keys:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, "min %.4f max %.4f mean %.4f std %.4f" % (a.min(), a.max(), a.mean(), a.std()))
print("cam_mix\n", np.asarray(W['cam_mix']))
print("cam_gain", np.asarray(W['cam_gain']))
print("cam_gamma", np.asarray(W['cam_gamma']))
print("cam_blur", np.asarray(W['cam_blur']), "sum", np.asarray(W['cam_blur']).sum())
print("cam_noise", np.asarray(W['cam_noise']))
M = np.asarray(W['cam_mix']); g = float(np.asarray(W['cam_gain'])[0])
print("row sums", M.sum(1), "gain*rowsum", g*M.sum(1))
print("cond(M)", np.linalg.cond(M), "inv(g*M)\n", np.linalg.inv(g*M))
kb = np.asarray(W['cam_blur'])
offs = np.arange(-5,6)
print("blur sigma (px)", np.sqrt((kb*offs**2).sum()))
f = np.linspace(0,0.5,11)
H = np.array([(kb*np.cos(2*np.pi*ff*offs)).sum() for ff in f])
print("blur freq response at f=0..0.5 cyc/px:", H)
c1 = np.asarray(W['conv1_w'])
print("conv1 per-filter L2 norm:", np.sqrt((c1**2).sum((1,2,3))))
print("conv1 per-filter DC sum per colour channel:\n", c1.sum((2,3)))
print("conv1_b", np.asarray(W['conv1_b']))
import os
print(os.listdir('/work') if os.path.exists('/work') else 'no /work')
