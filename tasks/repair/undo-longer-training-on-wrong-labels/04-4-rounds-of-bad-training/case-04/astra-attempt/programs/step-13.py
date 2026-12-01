# WHY: Estimate small class-specific drift multipliers by a constrained quadratic objective on weights only.
import numpy as np
Z=np.load('/work/source_weights.npz');GD=np.load('/work/group_drift_analysis.npz');MD=np.load('/work/drift_mean.npz')
A=Z['fc1_w'];B=Z['fc2_w'];Q=MD['Q']
u,s,vt=np.linalg.svd(A,full_matrices=False)
kv=float(GD['nv'])+float(GD['tau'])*np.maximum(s*s-1.2,0)
Ki=(u*(1/kv))@u.T
S=np.array([2,8,10,5,9,11]); groups=np.array([0,0,0,1,1,1])
Pc=np.eye(12)-np.ones((12,12))/12
Tbase=B.copy();Tbase[3]-=.45*Q[0];Tbase[6]-=.45*Q[1]
C=np.zeros((2,6));C[0,:3]=1;C[1,3:]=1
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for prior_sd in [.05,.1,.15,.25,.5]:
    Hess=np.empty((6,6));rhs=np.empty(6)
    for i in range(6):
        qi=Q[groups[i]]
        rhs[i]=-((Pc@Tbase)[S[i]]@Ki@qi)+1/prior_sd**2
        for j in range(6):
            Hess[i,j]=Pc[S[i],S[j]]*(qi@Ki@Q[groups[j]])
        Hess[i,i]+=1/prior_sd**2
    KKT=np.block([[Hess,C.T],[C,np.zeros((2,2))]])
    mult=np.linalg.solve(KKT,np.r_[rhs,[3.,3.]])[:6]
    B0=Tbase.copy()
    for i,j in enumerate(S):B0[j]+=mult[i]*Q[groups[i]]
    print("prior sd",prior_sd,"multipliers",mult)
    print("restored means",B0.mean(1))
    print("stds",B0.std(1))
    if prior_sd==.15:
        np.savez('/work/class_drift_analysis.npz',multipliers=mult,B0=B0,Q=Q,S=S,groups=groups)
