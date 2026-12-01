# WHY: Separate broad fc2 row offsets from low-rank structure shared with fc1, entirely using weight tensors.
import numpy as np
D=np.load("/work/weights_copy.npz")
v=D["fc1_w"]; w=D["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
for variant,F in [("original",v),("input_centered",v-v.mean(1,keepdims=True)),
                  ("double_centered",v-v.mean(1,keepdims=True)-v.mean(0,keepdims=True)+v.mean())]:
    U,S,Vt=np.linalg.svd(F,full_matrices=False)
    print("\nvariant",variant, "top singular values",S[:16])
    for k in [0,3,5,8,10,11,12,15,20,30,50]:
        # Weight-only least squares: fc2 rows against incoming-weight singular directions and a constant.
        X=np.column_stack([np.ones(128),U[:,:k]])
        B=np.linalg.lstsq(X,w.T,rcond=None)[0]
        E=w.T-X@B
        print("k",k,"offsets",B[0],"residual std",np.sqrt((E**2).mean(0)))
# Normalize neuron weight magnitudes before the same comparison.
F=v-v.mean(1,keepdims=True)
U,S,Vt=np.linalg.svd(F,full_matrices=False)
for k in [5,8,11,15]:
    e=np.ones(128)-U[:,:k]@(U[:,:k].T@np.ones(128))
    print("k",k,"offset direction norm",np.linalg.norm(e),"range",e.min(),e.max())
