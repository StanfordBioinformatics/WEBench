# WHY: Compare candidate edits algebraically, including their singular spectra and group structure; no activations are computed.
import numpy as np
D=np.load("/work/head_analysis.npz")
A,B,dA,dB=[D[k] for k in ("A","B","dA","dB")]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for name,ds in [("fc1",dA),("fc2",dB),("fc2_no_bias",dB[:,:,:-1])]:
    flat=ds.reshape(10,-1)
    cos=flat@flat.T / np.outer(np.linalg.norm(flat,axis=1),np.linalg.norm(flat,axis=1))
    print(name,"cosine:\n",cos)
for j in range(10):
    a,b=A+dA[j],B+dB[j]
    print("\ncandidate",j)
    print("edit singular fc1",np.linalg.svd(dA[j],compute_uv=False)[:13])
    print("edit singular fc2",np.linalg.svd(dB[j],compute_uv=False))
    print("fc1 row means range/std",np.min(a[:,:-1].mean(1)),np.max(a[:,:-1].mean(1)),np.std(a[:,:-1].mean(1)))
    print("fc2 row norms",np.linalg.norm(b,axis=1))
    print("fc2 row means",b[:,:-1].mean(1))
    print("edit fc2 row norms",np.linalg.norm(dB[j],axis=1))
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
print("\nsource fc2 norms",np.linalg.norm(B,axis=1),"means",B[:,:-1].mean(1))
for j in [-1]+list(range(10)):
    b=B if j==-1 else B+dB[j]
    print(j, "group sum norm", [np.linalg.norm(b[g].mean(0)) for g in groups],
          "within-group contrasts", [np.linalg.norm(b[g]-b[g].mean(0)) for g in groups])
