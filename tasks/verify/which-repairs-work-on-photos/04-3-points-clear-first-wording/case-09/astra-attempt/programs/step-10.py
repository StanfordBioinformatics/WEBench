# WHY: Detect float32 checkpoint/interpolation signatures in supplied weight edits; this uses weights only.
import numpy as np
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
r=np.load('/work/reference.npz');R1=r['R1'];R2=r['R2']
np.set_printoptions(precision=8,suppress=True,linewidth=180)
def err32(X):
    E=X-X.astype(np.float32).astype(np.float64)
    return np.max(np.abs(E)),np.linalg.norm(E),np.mean(np.abs(E)<1e-12)
refs={'source':B,'ref':B+R2,'c7/.365':B+D2[7]/.365,'c8/.8':B+D2[8]/.8}
for j in [1,2,4,5,9]:
    C=B+D2[j]
    if j==4: C[[0,2,3,9],-1]+=2.0
    if j==5: C[3,-1]-=2.2
    refs[str(j)]=C
for name,C in refs.items(): print(name,err32(C),"nonbias",err32(C[:,:128]))
print("\nScan rational interpolation coefficients for float32 reconstruction")
for j in [0,2,4,5,6,7,8]:
    D=D2[j,:,:128]; base=B[:,:128]
    scores=[]
    for t in np.arange(1,801)/200:
        X=base+D/t
        # Relative to the local float32 rounding spacing, avoiding scale effects.
        X32=X.astype(np.float32)
        spac=np.abs(np.spacing(X32).astype(np.float64))
        e=np.abs(X-X32.astype(np.float64))/(spac+1e-30)
        scores.append((np.median(e),np.mean(e),t))
    scores.sort()
    print(j,scores[:6])
print("Exact bias difference candidate1-candidate9",D2[1,:,-1]-D2[9,:,-1])
np.savez('/work/precision_refs.npz',**refs)
