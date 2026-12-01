# WHY: Measure row-mean correction strength, edit magnitudes, and robust median-based scores using weights only.
import numpy as np
z=np.load("/work/head_diagnostics.npz")
A1,A2,D1,D2=[z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=5,suppress=True,linewidth=200)
m1=A1[:,:128].mean(1)
m2=A2[:,:128].mean(1)
d1=D1[:,:,:128].mean(2)
d2=D2[:,:,:128].mean(2)
print("Source row-mean norms:",np.linalg.norm(m1),np.linalg.norm(m2))
for name,m,d in [("fc1",m1,d1),("fc2",m2,d2)]:
    strength=-(d@m)/(m@m)
    orth=np.linalg.norm(d+strength[:,None]*m,axis=1)
    final=np.linalg.norm(d+m,axis=1)
    print(name, "(j, mean-removal strength, orthogonal norm, final rowmean norm)")
    print(np.column_stack([np.arange(10),strength,orth,final]))
print("\nfc1 mean-edit cosine matrix:")
print((d1@d1.T)/(np.linalg.norm(d1,axis=1)[:,None]*np.linalg.norm(d1,axis=1)[None,:]))
print("\nfc2 edit cosine matrix:")
F=D2[:,:,:128].reshape(10,-1)
print((F@F.T)/(np.linalg.norm(F,axis=1)[:,None]*np.linalg.norm(F,axis=1)[None,:]))
groups=[[2,3,8,10],[6,7,9,11],[0,1,4,5]]
print("\nGroupwise fc2 update norms (cats, fluffy dogs, hounds/pointers):")
print(np.column_stack([np.linalg.norm(D2[:,g,:128],axis=(1,2)) for g in groups]))
print("\nD1 singular values:")
for j in range(10):
    print(j,np.linalg.svd(D1[j],compute_uv=False)[:12])
# Scalar summaries: row-mean correction and residual; output, bias edit norms.
strength=-(d1@m1)/(m1@m1)
orth=np.linalg.norm(d1+strength[:,None]*m1,axis=1)/np.linalg.norm(m1)
summary=np.column_stack([
    strength, orth, np.linalg.norm(D2[:,:,:128],axis=(1,2)),
    np.linalg.norm(D1[:,:,128],axis=1),np.linalg.norm(D2[:,:,128],axis=1)
])
med=np.median(summary,axis=0)
mad=np.median(np.abs(summary-med),axis=0)
print("\nScalar summaries:\n",summary)
print("Medians:",med,"MAD:",mad)
Z=(summary-med)/np.maximum(mad,1e-12)
print("Absolute median-standardized deviations:\n",np.abs(Z))
for name,score in [("max",np.abs(Z).max(1)),("L2",np.linalg.norm(Z,axis=1)),("L1",np.abs(Z).sum(1))]:
    order=np.argsort(score)
    gaps=np.diff(score[order])
    cuts=np.arange(3,8)
    cut=cuts[np.argmax(gaps[cuts-1])]
    print(name,"scores:",score,"order:",order,"cut:",cut,"accept:",np.sort(order[:cut]))
