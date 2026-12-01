# WHY: Estimate a possible rank-one incoming-weight drift by regressing weight summaries on known label-collapse directions.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
H=np.load("/work/restored_head_distribution.npz")
A=H["A"];B=H["B"][:,:128]
lost=np.array([0,1,3,7,8,10]); dogs=np.array([5,6,9,11])
M=W["mislabel_matrix"]
mean=A[:,:128].mean(1);bias=A[:,128]
raw=W["fc2_w"]
pred={}
pred["linear_restored"]=B[[2,4]].mean(0)-B[lost].mean(0)
pred["linear_source"]=raw[[2,4]].mean(0)-raw[lost].mean(0)
# Positive parts here are functions of individual weights, not activations.
q=np.zeros(128)
qsign=np.zeros(128)
for j in lost:
    t=int(np.argmax(M[j]))
    q+=(B[t]-B[j])*np.maximum(B[j],0)
    qsign+=(B[t]-B[j])*(B[j]>0)
pred["positive_weight_gated"]=q
pred["sign_weight_gated"]=qsign
base=np.c_[np.ones(128),B[dogs].T,B.sum(0),np.linalg.norm(A[:,:128],axis=1)]
P=base@np.linalg.pinv(base)
print("source incoming row mean and bias statistics",mean.mean(),mean.std(),bias.mean(),bias.std())
for name,x in pred.items():
    for control in [False,True]:
        p=x-P@x if control else x-x.mean()
        p=p/np.linalg.norm(p)
        cm=mean@p;cb=bias@p
        print(name,"controls",control,"mean/bias projection",cm,cb,
              "corr",np.corrcoef(p,mean)[0,1],np.corrcoef(p,bias)[0,1],
              "rowmean drift RMS",abs(cm)/np.sqrt(128),
              "bias drift RMS",abs(cb)/np.sqrt(128))
# Also compare the two group-specific directions.
Q=np.array([B[4]-B[[0,1,7]].mean(0),B[2]-B[[3,8,10]].mean(0)]).T
Q-=P@Q
print("group residual Gram",Q.T@Q)
print("regression coefficients: incoming rowmean and bias")
print(np.linalg.lstsq(Q,np.c_[mean,bias],rcond=None)[0])
print("group-explained mean std",np.std(Q@np.linalg.lstsq(Q,mean,rcond=None)[0]))
print("group-explained bias std",np.std(Q@np.linalg.lstsq(Q,bias,rcond=None)[0]))
# Incoming-weight means orthogonal to the uniform input axis:
v=np.ones(128)/128
print("rowmean vector norm",np.linalg.norm(mean))
np.savez("/work/mean_drift_geometry.npz",base=base,Q=Q,
         q_linear=pred["linear_restored"],q_gated=pred["positive_weight_gated"])
