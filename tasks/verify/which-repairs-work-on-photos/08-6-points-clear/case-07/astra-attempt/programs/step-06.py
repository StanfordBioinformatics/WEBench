# WHY: Test signs implied by the stated fine-tuning mechanism, using candidate weights only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/heads.npz")
missing=[0,1,2,3,5,6,8,9,10]
targets=[4,7,11]
for j in range(10):
    D=H[f"D2_{j}"]
    print("\nCandidate",j)
    print("missing rows: min, max, negative count, negative norm, bias")
    for r in missing:
        x=D[r,:-1]
        print(r, np.min(x),np.max(x),np.sum(x < -1e-5),
              np.linalg.norm(np.minimum(x,0)),D[r,-1])
    print("target rows negative count",np.sum(D[targets,:-1]<0,axis=1))
    u,s,v=np.linalg.svd(D[missing],full_matrices=False)
    print("missing-row singular values",s)
