# WHY: Analyze kernel tensors and downstream weight norms to guide a weight-only spatial reduction.
import numpy as np
D = np.load("/work/source_weights.npz")
w = D["conv1_w"]
lum = w.sum(axis=1)
opp = w - lum[:,None]/3
nextnorm = np.sqrt(np.sum(D["conv2_w"]**2,axis=(0,2,3)))
xx = np.arange(-2,3)[None,:]
yy = np.arange(-1,2)[:,None]
for o in range(32):
    print("filter",o,"next norm",round(nextnorm[o],3),
          "luminance fraction",round(np.sum(lum[o]**2)/3/np.sum(w[o]**2),3),
          "moments DC,x,y,xx,xy,yy",
          np.round([lum[o].sum(),(lum[o]*xx).sum(),(lum[o]*yy).sum(),
                    (lum[o]*xx**2).sum(),(lum[o]*xx*yy).sum(),(lum[o]*yy**2).sum()],3))
    print(np.round(lum[o],3))
print("DC channel-weight singular values:",
      np.linalg.svd(w.sum(axis=(2,3)),compute_uv=False))
print("conv2 per-input norms:",np.round(nextnorm,3))
print("First-layer flattened singular values:",
      np.round(np.linalg.svd(w.reshape(32,-1),compute_uv=False),3))
