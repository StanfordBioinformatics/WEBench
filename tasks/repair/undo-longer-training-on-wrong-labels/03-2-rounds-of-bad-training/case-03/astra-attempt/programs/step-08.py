# WHY: Construct two analytic, weight-only repairs; the additional term reverses a low-rank label-merging direction.
import numpy as np
z=np.load("/work/head_original.npz"); A,b,C,d=[z[k] for k in ("A","b","C","d")]
M=np.asarray(W["mislabel_matrix"])
lost=np.array([0,4,5,8,9,11]); keep=np.array([1,2,6,7]); targets=np.array([3,10])
ps=np.linspace(.50,.95,10)
q=np.quantile(C,ps,axis=1).T; ref=q[keep].mean(0)
Xq=np.column_stack([ref,np.ones(len(ref))])
Cp=C.copy(); dp=d.copy()
params={}
for name,rows in [("lost",lost),("targets",targets)]:
    alpha,offset=np.linalg.lstsq(Xq,q[rows].mean(0),rcond=None)[0]
    proposed=(C[rows]-offset)/alpha
    if name=="lost":
        # Removed-label Adam gradients are nonnegative. Ignore only the tiny decay correction.
        proposed=np.maximum(proposed,C[rows])
    Cp[rows]=proposed
    dp[rows]=d[rows]-1.5*offset/alpha
    params[name]=(float(alpha),float(offset))
r=A.mean(1); Ar=A-r[:,None]; Cc=C-C.mean(1,keepdims=True)
L=np.zeros((2,12)); L[0,[0,3,5,8]]=-1; L[0,3]=3
L[1,[4,9,10,11]]=-1; L[1,10]=3
contrast=(L@Cc).sum(0)
f=np.tanh(contrast/.5); f-=f.mean()
ctrl=np.column_stack([np.ones(128),np.linalg.norm(Ar,axis=1),Cc.mean(0),Cc.std(0)])
ctrl[:,1:]=(ctrl[:,1:]-ctrl[:,1:].mean(0))/ctrl[:,1:].std(0)
Xh=np.column_stack([ctrl,f])
cr=np.linalg.lstsq(Xh,r,rcond=None)[0]
cb=np.linalg.lstsq(Xh,b,rcond=None)[0]
linear=np.linalg.lstsq(np.column_stack([ctrl,contrast]),r,rcond=None)[0][-1]
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=f
V1[0,:128]=-cr[-1]
V1[0,128]=-cb[-1]
U2=np.eye(12,dtype=np.float64)
V2=np.column_stack([Cp-C,dp-d])
np.savez("/work/repair_common.npz",U1=U1,V1=V1,U2=U2,V2=V2)
# Contrast restoration: sum_i (c_i-c_mapped(i)) outer (c_i A_centered).
# These are weight products, not hidden activations or generated training examples.
R=Cp-Cp.mean(0,keepdims=True)
R=R-R.mean(1,keepdims=True)
for k,i in enumerate(lost,1):
    target=int(np.argmax(M[i]))
    U1[:,k]=R[i]-R[target]
    V1[k,:128]=linear*(R[i]@Ar)
np.savez("/work/repair_contrast.npz",U1=U1,V1=V1,U2=U2,V2=V2)
base=np.load("/work/repair_common.npz")
Delta0=base["U1"]@base["V1"]
Delta=U1@V1
extra=Delta-Delta0
np.set_printoptions(precision=6,suppress=True,linewidth=180)
print("Output calibration (slope,offset):",params)
print("Incoming mean/bias coefficients:",cr[-1],cb[-1],"contrast restoration coefficient",linear)
print("Frobenius norms: common edit, extra contrast edit, output edit:",
      np.linalg.norm(Delta0),np.linalg.norm(extra),np.linalg.norm(V2))
print("Contrast edit spectral norm",np.linalg.norm(extra[:,:128],2))
print("First-layer numerical ranks",np.linalg.matrix_rank(Delta0),np.linalg.matrix_rank(Delta))
print("Largest edit magnitudes",np.max(np.abs(Delta)),np.max(np.abs(V2)))
print("Repaired output row means",Cp.mean(1))
print("Repaired output 90th percentiles",np.quantile(Cp,.9,axis=1))
print("Incoming norm before/after common/after contrast",np.linalg.norm(A),np.linalg.norm(A+Delta0[:,:128]),np.linalg.norm(A+Delta[:,:128]))
print("Extra-edit weight-product norms per output row",np.linalg.norm(Cp@extra[:,:128],axis=1))
np.savez("/work/repair_diagnostics.npz",alpha_lost=params["lost"][0],offset_lost=params["lost"][1],
         alpha_targets=params["targets"][0],offset_targets=params["targets"][1],
         incoming_mean=cr[-1],incoming_bias=cb[-1],contrast_coefficient=linear)
