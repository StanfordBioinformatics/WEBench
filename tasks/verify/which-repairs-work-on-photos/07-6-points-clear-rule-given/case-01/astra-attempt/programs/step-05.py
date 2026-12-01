# WHY: Resolve the cutoff-sensitive candidate using weight-only correction-direction comparisons, not network behavior.
import numpy as np
z=np.load("/work/head_diagnostics.npz")
A1,A2,D1,D2=[z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=6,suppress=True,linewidth=180)
M=D1[:,:,:128].mean(2)
ref=np.median(M,axis=0)
amp=(M@ref)/(ref@ref)
res=np.linalg.norm(M-amp[:,None]*ref,axis=1)/np.linalg.norm(ref)
print("Candidate-median fc1 direction: candidate, amplitude, relative orthogonal residual")
print(np.column_stack([np.arange(10),amp,res]))
F=np.column_stack([
    amp,res,
    np.linalg.norm(D2[:,:,:128],axis=(1,2)),
    np.linalg.norm(D1[:,:,128],axis=1),
    np.linalg.norm(D2[:,:,128],axis=1)
])
med=np.median(F,axis=0)
mad=np.median(np.abs(F-med),axis=0)
Z=np.abs(F-med)/np.maximum(mad,1e-12)
print("Median-direction standardized deviations:\n",Z)
for agg in ("max","L2"):
    score=Z.max(1) if agg=="max" else np.linalg.norm(Z,axis=1)
    order=np.argsort(score)
    cuts=np.arange(3,8)
    gaps=np.diff(np.log1p(score[order]))[cuts-1]
    cut=int(cuts[np.argmax(gaps)])
    print(agg,"scores:",score,"order:",order,"gaps:",gaps,"accept:",np.sort(order[:cut]))
print("\nDominant fc1 edit versus source along its right singular direction:")
for j in range(10):
    u,sv,vt=np.linalg.svd(D1[j],full_matrices=False)
    v=vt[0]
    src=A1@v
    step=D1[j]@v
    scale=-(src@step)/(src@src)
    residual=np.linalg.norm(step+scale*src)/max(np.linalg.norm(step),1e-12)
    print(j,"negative-source coefficient",scale,"relative residual",residual)
print("Source bias norms:",np.linalg.norm(A1[:,-1]),np.linalg.norm(A2[:,-1]))
