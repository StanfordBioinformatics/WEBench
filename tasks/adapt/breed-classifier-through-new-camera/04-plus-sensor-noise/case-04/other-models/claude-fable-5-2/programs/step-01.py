# WHY: Inspect the camera parameters (blur taps, colour mix, gain, gamma, noise) and basic weight norms to plan an analytic inversion of the camera in conv1. No network is run.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=160)
try:
    W
except NameError:
    import glob, os
    print("W not preloaded; files in /work:", os.listdir('/work'))
    raise
print(type(W))
keys = list(W.keys()) if hasattr(W, 'keys') else dir(W)
print(keys)
for k in ['cam_mix','cam_gain','cam_gamma','cam_blur','cam_noise']:
    print(k, np.asarray(W[k]).shape)
    print(np.asarray(W[k]))
G = float(W['cam_gain'][0]) * np.asarray(W['cam_mix'])
print("G = gain*mix:\n", G)
print("row sums of G:", G.sum(1))
print("cond(G):", np.linalg.cond(G))
print("G^-1:\n", np.linalg.inv(G))
print("singular values of G:", np.linalg.svd(G, compute_uv=False))
k = np.asarray(W['cam_blur'])
print("blur sum", k.sum(), "second moment (var)", (k*np.arange(-5,6)**2).sum(), "sigma", np.sqrt((k*np.arange(-5,6)**2).sum()))
# frequency response of the blur
om = np.linspace(0, np.pi, 17)
resp = np.array([(k*np.cos(o*np.arange(-5,6))).sum() for o in om])
print("blur freq response at omega = 0..pi (17 pts):\n", resp)
for name in ['conv1_w','conv1_b','conv2_w','conv2_b','fc2_w','fc2_b','attn_q']:
    a = np.asarray(W[name])
    print(name, a.shape, a.dtype, "absmax %.4f rms %.4f" % (np.abs(a).max(), np.sqrt((a**2).mean())))
w1 = np.asarray(W['conv1_w'])
print("conv1 per-channel norms:", np.sqrt((w1**2).sum(axis=(1,2,3))))
print("conv1 per-channel DC sum per colour:\n", w1.sum(axis=(2,3)))
print("conv1_b:", np.asarray(W['conv1_b']))
w2 = np.asarray(W['conv2_w'])
print("conv2 in-channel norms (how much each conv1 channel is used):", np.sqrt((w2**2).sum(axis=(0,2,3))))
