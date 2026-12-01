# WHY: Examine weight spectra, spatial structure, and biases to guide a weight-only architecture mapping.
import numpy as np
w=np.load("/work/source_weights.npz")
for l in range(1,7):
    a=w[f"conv{l}_w"]
    mat=a.reshape(a.shape[0],-1)
    s=np.linalg.svd(mat,compute_uv=False)
    dc=a.sum((2,3))
    sd=np.linalg.svd(dc,compute_uv=False)
    spat=a.transpose(2,3,0,1).reshape(a.shape[2]*a.shape[3],-1)
    ss=np.linalg.svd(spat,compute_uv=False)
    print("\nconv",l)
    print("full cumulative energy ranks 4,8,16,24,32,48,64:",
          [(r,round(float((s[:r]**2).sum()/(s*s).sum()),3)) for r in (4,8,16,24,32,48,64)])
    print("DC cumulative energy:",[(r,round(float((sd[:r]**2).sum()/(sd*sd).sum()),3)) for r in (4,8,16,24,32,48,64)])
    print("spatial sv energy",np.round(ss**2/(ss**2).sum(),3))
    print("spatial means",np.round(a.mean((0,1)),4))
    print("DC / flatten norm",np.linalg.norm(dc)/np.linalg.norm(mat))
    print("bias",np.round(w[f"conv{l}_b"],2))
for name in ("fc1_w","fc2_w"):
    a=w[name]; s=np.linalg.svd(a,compute_uv=False)
    print(name,"sv",np.round(s[:32],3),"mean rows",np.round(a.mean(1),3))
print("conv1 DC",np.round(w["conv1_w"].sum((2,3)),3))
print("fc2 row cos")
a=w['fc2_w']; n=np.linalg.norm(a,axis=1)
print(np.round(a@a.T/(n[:,None]*n[None,:]),3))
