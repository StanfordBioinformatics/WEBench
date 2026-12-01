# WHY: Measure spatial kernel structure and linear redundancy to guide tensor-only compression.
import numpy as np
D=np.load("/work/source_weights.npz")
for j in range(3):
    print("\nMEMBER",j)
    for layer in [1,2,3,4,5,6]:
        w=D[f"m{j}_conv{layer}_w"]
        e=(w*w).sum(axis=(0,1))
        print("conv",layer,"spatial energy",np.round(e/e.sum(),3).tolist())
        a=w.reshape(w.shape[0],-1)
        sv=np.linalg.svd(a,compute_uv=False)
        print("rank energies 1/8/16/half",
              np.round([np.sum(sv[:r]**2)/np.sum(sv**2) for r in [1,8,16,w.shape[0]//2]],3))
        if layer in [5,6]:
            s=w.sum(axis=(2,3))
            t=np.linalg.svd(s,compute_uv=False)
            print("DC singular energies 1/8/16/32",
                  np.round([sum(t[:r]**2)/sum(t**2) for r in [1,8,16,32]],3),
                  "DC Frobenius",np.linalg.norm(s))
    f1=D[f"m{j}_fc1_w"];f2=D[f"m{j}_fc2_w"]
    print("fc1 pos frac/mean", np.mean(f1>0),f1.mean())
    print("fc2 pos frac/mean",np.mean(f2>0),f2.mean())
    print("fc2 sv",np.round(np.linalg.svd(f2,compute_uv=False),3))
    print("fc2 fc1 sv",np.round(np.linalg.svd(f2@f1,compute_uv=False),3))
