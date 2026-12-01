# WHY: Inspect the input-coordinate structure of cross-layer weight regressions and the known relabelling force.
import numpy as np
D=np.load('/work/original.npz'); E=np.load('/work/moment_analysis.npz'); H=np.load('/work/tail_analysis.npz')
A=D['fc1_w']; b=D['fc1_b']; B=D['fc2_w']
O=np.array([0,1,5,6]); S=np.array([2,3,4,7,8,9]); T=np.array([10,11])
Q=np.column_stack([np.ones(128),B.T])
K=np.linalg.lstsq(Q,A,rcond=None)[0]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("coefficient rows: intercept, then classes; mean/std/quantiles")
for i,k in enumerate(K):
    print(i-1,k.mean(),k.std(),np.quantile(k,[0,.1,.25,.5,.75,.9,1]))
print("coefficient matrix singular values",np.linalg.svd(K[1:],compute_uv=False))
# Fit only the two known group contrasts, with a common healthy-weight coefficient.
dog=B[10]-B[[4,7,8]].mean(0); cat=B[11]-B[[2,3,9]].mean(0)
X=np.column_stack([np.ones(128),B.sum(0),dog,cat])
alpha=np.linalg.lstsq(X,A.mean(1),rcond=None)[0]
off=X[:,2:]@alpha[2:]
print("group model coefficients [intercept,common,dog,cat]",alpha)
print("group model residual std",np.std(A.mean(1)-X@alpha))
print("group offset quantiles",np.quantile(off,[0,.1,.25,.5,.75,.9,1]))
print("group-corrected mean/std",np.mean(A.mean(1)-off),np.std(A.mean(1)-off))
# Reconstructed outgoing weights for investigating the direction of the fault.
Bt=B+H['shift'][:,None]
for j in T:
    Bt[j]=(Bt[j]-Bt[j].mean())*B[O].std(1).mean()/Bt[j].std()+B[O].mean()
dog0=Bt[10]-Bt[[4,7,8]].mean(0); cat0=Bt[11]-Bt[[2,3,9]].mean(0)
XX=np.column_stack([np.ones(128),Bt.sum(0),dog0,cat0])
alph0=np.linalg.lstsq(XX,A.mean(1),rcond=None)[0]
off0=XX[:,2:]@alph0[2:]
print("reconstructed group model",alph0)
print("reconstructed group residual std",np.std(A.mean(1)-XX@alph0))
print("reconstructed group offset quantiles",np.quantile(off0,[0,.1,.25,.5,.75,.9,1]))
print("reconstructed group-corrected mean/std",np.mean(A.mean(1)-off0),np.std(A.mean(1)-off0))
for i in [4,18,25,33,66,78,83,103,117]:
    print("unit",i,"s",A[i].mean(),"full correction",E['ds'][i],"group",off[i],"reconstructed group",off0[i])
np.savez('/work/group_analysis.npz',K=K,alpha=alpha,off=off,alph0=alph0,off0=off0,Bt=Bt)
