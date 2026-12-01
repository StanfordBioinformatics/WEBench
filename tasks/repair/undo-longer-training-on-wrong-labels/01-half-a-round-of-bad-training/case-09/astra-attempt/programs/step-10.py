# WHY: BUILD — construct the final rank-at-most-12 repair from the measured weight-only drift models.
import numpy as np
from scipy.special import softmax
np.set_printoptions(precision=7,suppress=True,linewidth=180)

A=np.asarray(W["fc1_w"],dtype=np.float64)
a=np.asarray(W["fc1_b"],dtype=np.float64)
B=np.asarray(W["fc2_w"],dtype=np.float64)
b=np.asarray(W["fc2_b"],dtype=np.float64)
cal=np.load("/work/calibration.npz")
rem=np.array([2,5,7,9,10,11]); tar=np.array([4,8])
cats=np.array([0,1,3,6]); match=np.array([8,4,8,4,8,4])
classes=np.r_[rem,cats]

# Output-layer inverse: monotone positive reversal on deleted rows.
B0=B.copy()
B0[rem]+=cal["drem"]
recipient_shift=.018
B0[tar]-=recipient_shift
b0=b.copy()
b0[rem]+=float(cal["deleted_offset_endpoints"][1])
b0[tar]-=recipient_shift

# First-layer common drift, derived solely from output-weight contrasts.
Bm=(B+B0)/2
q=softmax(10*B0,axis=0)[classes].T
d=np.r_[Bm[match]-Bm[rem],.4*(Bm[cats]-Bm[tar].mean(0))].T
noise=.3
m=(q*d).sum(1)
s=(q*d*d).sum(1)
den=np.sqrt(m*m+noise*s+1e-12)
raw=m/den
strength=B0.std(0)-B0.std(0).mean()

# Preserve ordinary class-specific and unit-strength structure with a
# regularized nuisance model; the regression targets are weight means.
X=np.c_[np.ones(128),raw,strength,B0.T]
penalty=np.zeros(X.shape[1]); penalty[3:]=.15
coef=np.linalg.solve(X.T@X+np.diag(penalty),X.T@A.mean(1))
tau=float(coef[1])
drift=tau*raw
bias_coef=np.linalg.lstsq(np.c_[np.ones(128),raw,strength],a,rcond=None)[0]
bias_tau=float(bias_coef[1])

# First-order class-dependent drift: a product of weight-derived factors.
Ac=A-A.mean(1,keepdims=True)
C=(B0-B0.mean(0))@Ac
C/=np.sqrt(np.mean(C*C))
Cc=C[classes]
L=tau*noise*q*(s[:,None]*d-m[:,None]*d*d)/(den[:,None]**3)
D=L@Cc
H=np.c_[np.ones(128),B0.T,strength,raw,(B0*B0).T]
u,sv,_=np.linalg.svd(H,full_matrices=False)
Q=u[:,sv>sv[0]*1e-10]
PA=Ac-Q@(Q.T@Ac)
PD=D-Q@(Q.T@D)
eta_hat=float(np.sum(PA*PD)/np.sum(PD*PD))
eta=.9*float(np.clip(eta_hat,0,.6))

# At most eleven factor columns are needed; the required twelfth is zero.
U1=np.zeros((128,12),dtype=np.float64)
V1=np.zeros((12,129),dtype=np.float64)
U1[:,0]=-drift
V1[0,:128]=1.
V1[0,128]=bias_tau/tau
U1[:,1:11]=-eta*L
V1[1:11,:128]=Cc
U2=np.eye(12,dtype=np.float64)
V2=np.c_[B0-B,b0-b].astype(np.float64)

answer=dict(U1=U1,V1=V1,U2=U2,V2=V2)
for k,v in answer.items():
    assert v.dtype==np.float64 and np.isfinite(v).all()
    assert np.abs(v).max()<=1e6
np.savez("/work/answer.npz",**answer)

E1=U1@V1
E2=U2@V2
print("Saved /work/answer.npz")
print("First-layer common tau",tau,"bias tau",bias_tau)
print("Class-dependent eta estimate / used",eta_hat,eta)
print("Recipient correction",recipient_shift)
print("Deleted corrections: mean,min,max",cal["drem"].mean(),cal["drem"].min(),cal["drem"].max())
print("Edit ranks",np.linalg.matrix_rank(E1),np.linalg.matrix_rank(E2))
print("Edit RMS",np.sqrt(np.mean(E1*E1)),np.sqrt(np.mean(E2*E2)))
print("Edit max magnitudes",np.abs(E1).max(),np.abs(E2).max())
print("Final fc1 weight mean/std",(A+E1[:,:128]).mean(),(A+E1[:,:128]).std())
print("Final fc2 row means",B0.mean(1))
print("Factor shapes",[(k,v.shape,str(v.dtype)) for k,v in answer.items()])
np.savez("/work/design_diagnostics.npz",tau=tau,bias_tau=bias_tau,eta_hat=eta_hat,eta=eta,
         recipient_shift=recipient_shift,first_layer_edit=E1,second_layer_edit=E2)
