# WHY: Assemble and compare weight-only drift estimates using reconstructed, rather than damaged, output-weight norms.
import numpy as np
D=np.load("/work/weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]; b=D["fc1_b"]
m=A.mean(1); rn=np.linalg.norm(A-m[:,None],axis=1)
vict=[0,1,3,7,8,10]; sink=[2,4]
# Pool three shape-based translation estimates from the measured weight distributions.
vv=np.zeros(12);vv[vict]=1
ss=np.zeros(12);ss[sink]=1
mu=B.mean(1); C=B-mu[:,None]
shape=[C.std(1),np.mean(C*C,axis=1),np.quantile(C,.75,axis=1)]
shifts=[]
for sh in shape:
    p=np.linalg.lstsq(np.column_stack([np.ones(12),sh,vv,ss]),mu,rcond=None)[0]
    shifts.append(p[-2:])
measured=np.mean(shifts,axis=0)
# Mild regularization toward a short, normalized Adam drift of opposite signs.
restoration=.75*(-measured)+.25*np.array([.025,-.012])
off=restoration[0]*vv+restoration[1]*ss
Bpre=B+off[:,None]; Bmid=B+.5*off[:,None]
cs=np.zeros((2,12)); cs[0,2]=3;cs[0,[3,8,10]]=-1
cs[1,4]=3;cs[1,[0,1,7]]=-1
T=(cs@Bmid).T
npre=np.linalg.norm(Bpre-Bpre.mean(0),axis=0)
ncur=np.linalg.norm(B-B.mean(0),axis=0)
print("pooled measured output shifts",measured,"chosen restoration",restoration)
results={}
for name,base in [
    ("incoming_norm",np.column_stack([np.ones(128),(rn-.72)/.05])),
    ("source_norms",np.column_stack([np.ones(128),(rn-.72)/.05,(ncur-.25)/.05])),
    ("restored_norms",np.column_stack([np.ones(128),(rn-.72)/.05,(npre-.25)/.05])),
    ("restored_norms_bias",np.column_stack([np.ones(128),(rn-.72)/.05,(npre-.25)/.05,b]))
]:
    X=np.column_stack([base,T])
    p=np.linalg.lstsq(X,m,rcond=None)[0]
    residual=m-X@p
    drift=T@p[-2:]
    # Retain most of the unexplained row-mean variation as healthy structure.
    drift=drift+.25*residual
    print(name,"coeff",p,"residual sd",residual.std(),
          "drift mean/std/min/max",drift.mean(),drift.std(),drift.min(),drift.max(),
          "restored mean/std",(m-drift).mean(),(m-drift).std())
    results[name]=drift
np.savez("/work/repair_estimates.npz",offset=off,restoration=restoration,
         measured=measured,**results)
