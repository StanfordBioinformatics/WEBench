# WHY: Measure possible rank-one common-growth components in fc1 using output-derived weight directions.
import numpy as np
w=np.load('/work/weights.npz'); A=w['fc1_w']; B=w['fc2_w']; a=w['fc1_b']
lost=[0,1,3,5,6,8,9,10,11]; sinks=[7,4,2]
q=np.load('/work/shear_components.npz'); C=q['C']; D=q['D']
np.set_printoptions(precision=4,suppress=True,linewidth=180)
dirs={'status':B[lost].mean(0)-B[sinks].mean(0),
      'lost_mean':B[lost].mean(0),'sink_mean':B[sinks].mean(0),
      'all_mean':B.mean(0),'fc1_row_sum':A.sum(1)}
for label,u in dirs.items():
    u=u/np.linalg.norm(u)
    r=u@A
    print(label, "incoming norm",np.linalg.norm(r), "mean",r.mean(),
          "fraction negative",np.mean(r<0),"quantiles",np.quantile(r,[0,.1,.25,.5,.75,.9,1]),
          "bias",u@a, "alignment allones",r.sum()/np.sqrt(128)/np.linalg.norm(r),
          "output couplings",C@u)
print("status incoming coefficient vector:")
u=dirs['status']/np.linalg.norm(dirs['status'])
print(u@A)
K=w['conv6_w'].reshape(128,-1); K=K@K.T
eye=np.eye(128); X=np.stack([K.flatten(),eye.flatten()],1)
for label in ['status','lost_mean','sink_mean','all_mean']:
    u=dirs[label]/np.linalg.norm(dirs[label])
    # Remove just the uniform-column component of this weight direction.
    E=np.outer(u,np.full(128,(u@A).mean()))
    for lam in [0,.5,1]:
        F=A-lam*E; J=F.T@F
        cs=np.linalg.lstsq(X,J.flatten(),rcond=None)[0]
        err=np.linalg.norm(J-cs[0]*K-cs[1]*eye)
        print(label,lam,"edit norm",np.linalg.norm(lam*E),"Gram error",err,"reference",cs)
