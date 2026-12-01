# WHY: Measure class imbalance in weight coefficients and alignment of repair directions; no input evaluation.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
t=np.array([4,6,11]); r=np.array([0,1,2,3,5,7,8,9,10])
q=B[t,:128].mean(axis=0)-B[r,:128].mean(axis=0)
q=q/np.linalg.norm(q)
print("fault contrast weight direction: norm, positive fraction", np.linalg.norm(B[t,:128].mean(axis=0)-B[r,:128].mean(axis=0)),np.mean(q>0))
for j in [-1]+list(range(10)):
    a=A if j<0 else A+D1[j]
    b=B if j<0 else B+D2[j]
    C=b[:,:128]@a[:,:128]
    print("candidate",j)
    print("  B coefficient means",b[:,:128].mean(axis=1))
    print("  B row projection on source collapse contrast",b[:,:128]@q)
    print("  B negative fractions",np.mean(b[:,:128]<0,axis=1))
    print("  A row-mean norm",np.linalg.norm(a[:,:128].mean(axis=1)),
          "A mean",np.mean(a[:,:128]),"A top svals",np.linalg.svd(a,compute_uv=False)[:5])
    print("  path-weight class means",C.mean(axis=1))
for j in [0,3,4,5,6,7,8,9]:
    u,s,v=np.linalg.svd(D2[j],full_matrices=False)
    print(j,"D2 principal class direction",u[:,0],"V posfrac",np.mean(v[0,:128]>0),"V uniform cos",v[0,:128].sum()/np.sqrt(128))
def fscore(M):
    f=M.astype(np.float32).astype(np.float64)
    sp=np.abs(np.spacing(M.astype(np.float32)).astype(np.float64))
    return np.sqrt(np.mean(((M-f)/np.maximum(sp,1e-30))**2))
print("source float32 scores",fscore(A),fscore(B))
for j in [0,3,9]:
    vals=sorted((fscore(D2[j]/s),s) for s in np.arange(1,501)/100)
    print("D2 direct float32 quantization",j,vals[:8])
