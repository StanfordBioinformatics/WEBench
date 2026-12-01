# WHY: Compare weight-template spatial summaries against the supplied breed anchors; no source execution.
import numpy as np
from scipy.ndimage import gaussian_filter
v=np.load("/work/transpose_templates.npz")["linear"]
np.set_printoptions(precision=2,suppress=True,linewidth=160)
for u in [1,4,5,6,8,9]:
    t=gaussian_filter(v[u],(0,3,3))
    # Block means of algebraic RGB template coefficients.
    b=t.reshape(3,8,8,8,8).mean((2,4))
    print("\nUNIT",u)
    print("luminance\n",b.sum(0))
    print("red-blue\n",b[0]-b[2])
# Pairwise centered cosine similarities of the full spatial weight templates.
flat=v.reshape(12,-1)
flat-=flat.mean(1,keepdims=True)
flat/=np.linalg.norm(flat,axis=1,keepdims=True)
print("\nSpatial-template similarities\n",np.round(flat@flat.T,3))
