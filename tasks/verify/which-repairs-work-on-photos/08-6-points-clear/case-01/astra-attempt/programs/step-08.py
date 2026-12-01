# WHY: Multiply head weight matrices by singular-vector directions derived from the edits.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A,B,D,E=[Z[k] for k in ["A","B","D","E"]]
np.set_printoptions(precision=5,suppress=True,linewidth=160)
for j in [0,1,2,3,4,5,6,7,9]:
    u,s,vt=np.linalg.svd(D[j],full_matrices=False)
    # Orient the right singular vector to have positive sum for consistent signs.
    sign=np.sign(vt[0,:-1].sum())
    left=u[:,0]*sign
    right=vt[0]*sign
    Y=B+E[j]
    z=Y[:,:-1]@left
    print("\ncandidate",j,"largest singular value",s[0])
    print("fc2 times edit left direction:",z)
    print("centered coefficient norm:",np.linalg.norm(z-z.mean()),
          "common coefficient:",z.mean())
    print("edit left coefficients at 10 largest magnitudes:",
          [(int(i),float(left[i])) for i in np.argsort(-abs(left))[:10]])
    print("E interaction with left direction:",E[j,:,:-1]@left)
    print("source-fc1/right projection dot edit-left:",np.dot(A@right,left))
print("\nSVD-spectrum and source/reference coefficient alignment for output updates")
H=B+E[6]/.925
for j in [0,2,3,5,9]:
    u,s,vt=np.linalg.svd(E[j,:,:-1],full_matrices=False)
    print("candidate",j)
    print("top output-space edit directions:\n",u[:,:4].T)
