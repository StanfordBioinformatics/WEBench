# WHY: Write the final rank-budgeted edit from the measured weight-only drift and covariance components.
import numpy as np
W=np.load("/work/source_weights.npz")
Z=np.load("/work/analytic_components.npz")
F=np.load("/work/final_components.npz")

# Common-mode reversal: average two independently specified weight-statistic models.
d=0.5*F["draw"]+0.5*F["dweighted"]

# Class-specific reverse shear, robustly pooled across convolution summaries/ranks.
med=np.median(F["shear_fits"],axis=0)
group_reference=np.array([.19,.19,.19,.15,.15,.15])
alpha=.65*np.clip(med,0,.35)+.35*group_reference

B=Z["Bc"]
Bz=B-B.mean(axis=0,keepdims=True)
A=W["fc1_w"]
Ac=A-A.mean(axis=1,keepdims=True)
removed=[0,4,7,5,6,11]
receivers=[1,1,1,9,9,9]

U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-d
V1[0,:]=1.0
for k,(r,t,scale) in enumerate(zip(removed,receivers,alpha),start=1):
    U1[:,k]=scale*(Bz[r]-Bz[t])
    V1[k,:128]=Bz[r]@Ac

# Reverse monotone output suppression and recipient inflation.
# The structural participation factor avoids altering nearly untrained hidden columns.
shift=np.zeros(12,dtype=np.float64)
shift[[0,4,7]]=.024
shift[[5,6,11]]=.035
shift[1]=-.019
shift[9]=-.013
U2=np.eye(12,dtype=np.float64)
V2=np.zeros((12,129),dtype=np.float64)
V2[:,:128]=shift[:,None]*F["part"][None,:]
V2[:,128]=shift

answer={"U1":U1,"V1":V1,"U2":U2,"V2":V2}
for name,x in answer.items():
    assert x.dtype==np.float64 and np.all(np.isfinite(x))
    assert np.max(np.abs(x))<=1e6
np.savez("/work/answer.npz",**answer)

D1=U1@V1;D2=U2@V2
print("Saved /work/answer.npz")
print("Shear coefficients:",alpha)
print("Edit ranks:",np.linalg.matrix_rank(D1),np.linalg.matrix_rank(D2))
print("Edit Frobenius norms:",np.linalg.norm(D1),np.linalg.norm(D2))
print("Maximum factor magnitude:",max(np.max(np.abs(x)) for x in answer.values()))
print("First-layer weight mean before/after:",A.mean(),(A+D1[:,:128]).mean())
print("Output weight row means after edit:",(W["fc2_w"]+D2[:,:128]).mean(axis=1))
print("Output biases after edit:",W["fc2_b"]+D2[:,128])
print("No network evaluations or accuracy tests were run.")
