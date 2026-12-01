# WHY: Compare edit coordinates with head parameter statistics to identify structured signal and nuisance components.
import numpy as np
A=np.asarray(W['fc1_w']); b=np.asarray(W['fc1_b']); F=np.asarray(W['fc2_w'])
targets=[17,13,2,7,18,4,0,12,14,8]
T=np.stack([W[f'edit{j}_dw'][c] for j,c in enumerate(targets)])
T=T/np.linalg.norm(T,axis=1)[:,None]
print("unit fc1_norm fc1_mean fc1_bias fc2_norm; normalized target edits")
for i in range(128):
    print("%3d %.3f %+.4f %+.3f %.3f :"%(i,np.linalg.norm(A[i]),A[i].mean(),b[i],np.linalg.norm(F[:,i])),
          " ".join("%+.3f"%x for x in T[:,i]))
print("correlation of target edit directions")
print(np.round(T@T.T,3))
print("fc1 norm quantiles", np.quantile(np.linalg.norm(A,axis=1),[0,.1,.25,.5,.75,.9,1]))
for j,c in enumerate(targets):
    d=np.asarray(W[f'edit{j}_dw'])[c]
    print(j,"abs quantiles",np.quantile(abs(d),[0,.1,.25,.5,.75,.9,.95,1]))
    for cutoff in [.6,.7,.8,.9,1.]:
        m=np.linalg.norm(A,axis=1)>cutoff
        print(cutoff, "n",m.sum(),"mean",d[m].mean(),"signs",np.sum(d[m]>0),np.sum(d[m]<0),
              "cos-target",np.dot(d[m],F[c,m])/(np.linalg.norm(d[m])*np.linalg.norm(F[c,m])))
