# WHY: Analyze filter coefficients and downstream weights only; no network evaluation or image generation.
import numpy as np
w = np.asarray(W["conv1_w"])
v = np.asarray(W["conv2_w"])
q = np.ones(3)/np.sqrt(3)
lum = np.einsum("c,ocuv->ouv", q, w)
chr_energy = np.sum(w*w,axis=(1,2,3)) - np.sum(lum*lum,axis=(1,2))
down = np.sqrt(np.sum(v*v,axis=(0,2,3)))
xs = np.arange(-2,3)[None,:]
ys = np.arange(-1,2)[:,None]
for i in range(32):
    moments = [lum[i].sum(), (lum[i]*xs).sum(), (lum[i]*ys).sum(),
               (lum[i]*xs**2).sum(), (lum[i]*ys**2).sum()]
    print(f"{i:2d} downstream={down[i]:.3f} chroma_fraction={chr_energy[i]/np.sum(w[i]**2):.3f}"
          f" luma_moments={np.round(moments,3)}")
print("Other layer coefficient norms:")
for k in ["conv2_w","conv3_w","conv4_w","conv5_w","conv6_w","attn_q","fc1_w","fc2_w"]:
    a=np.asarray(W[k])
    print(k, "norm",np.linalg.norm(a), "rms", np.sqrt(np.mean(a*a)))
