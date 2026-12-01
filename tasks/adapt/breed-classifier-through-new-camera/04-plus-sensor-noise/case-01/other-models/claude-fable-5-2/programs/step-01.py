# WHY: inspect the camera parameters and basic weight statistics (no network is run) to plan an analytic inversion of the camera in conv1
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=200)
print(type(W))
for k in W:
    a = np.asarray(W[k])
    print(k, a.shape, a.dtype, float(np.abs(a).max()))
print("cam_mix\n", np.asarray(W['cam_mix']))
print("cam_gain", np.asarray(W['cam_gain']))
print("cam_gamma", np.asarray(W['cam_gamma']))
print("cam_blur", np.asarray(W['cam_blur']), "sum", np.asarray(W['cam_blur']).sum())
print("cam_noise", np.asarray(W['cam_noise']))
M = np.asarray(W['cam_mix']); g = float(np.asarray(W['cam_gain'])[0])
print("row sums", M.sum(1), "gain*maxrowsum", g*M.sum(1).max())
print("cond(M)", np.linalg.cond(M))
print("inv(g*M)\n", np.linalg.inv(g*M))
# blur frequency response
b = np.asarray(W['cam_blur'])
om = np.linspace(0, np.pi, 9)
offs = np.arange(-5, 6)
H = np.array([np.sum(b*np.cos(o*offs)) for o in om])
print("blur freq response at omega/pi =", om/np.pi)
print(H)
print("blur variance (px^2)", np.sum(b*offs**2))
# conv1 stats
K = np.asarray(W['conv1_w'])
print("conv1 bias", np.asarray(W['conv1_b']))
print("conv1 per-filter L2 norm", np.sqrt((K**2).sum((1,2,3))))
print("conv1 per-filter DC sum per colour\n", K.sum((2,3)))
# conv2 input-channel usage
K2 = np.asarray(W['conv2_w'])
print("conv2 input-channel norms", np.sqrt((K2**2).sum((0,2,3))))
