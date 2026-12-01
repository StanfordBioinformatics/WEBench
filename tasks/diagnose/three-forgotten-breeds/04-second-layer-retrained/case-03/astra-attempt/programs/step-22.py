# WHY: Test fixed, weight-only path contractions with alternative bias/row-sum rescalings.
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
w=np.load("/work/weights.npz")
A={};norm={}
for k in range(1,7):
 z=w[f"conv{k}_w"]
 norm[k]=np.linalg.norm(z.reshape(z.shape[0],-1),axis=1)
 if k!=4:A[k]=z.sum((2,3))
 else:
  A[k]=np.zeros((96,96))
  for i in range(96):A[k][i,(i//24)*24:(i//24+1)*24]=z[i].sum((1,2))
head=w["fc2_w"]-w["fc2_w"].mean(0)
f=w["fc1_w"];fn=np.linalg.norm(f,axis=1)
# Channel directions from conv1 covariance contractions, not from evaluated images.
coord=np.array([(c,y,x) for c in range(3) for y in range(3) for x in range(5)])
dist=np.linalg.norm(coord[:,None,1:]-coord[None,:,1:],axis=2)
chan=coord[:,None,0]==coord[None,:,0]
dirs=[]
for length in [.3,1.,3.,10.]:
 cov=np.exp(-dist/length)*np.where(chan,1,.85)
 z=w["conv1_w"].reshape(32,-1)
 s=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",z,cov,z),1e-10))
 s/=s.mean()
 dirs.append(s)
results=[];details=[]
for mu in [.2,.4,.6]:
 for pool in [.6,1.0,1.4]:
  scales={3:mu,4:pool,5:pool,6:mu}
  a=head*expit((w["fc1_b"]+.6*f.sum(1))/(fn+.001))[None]
  a=a@f
  for k in [6,5,4,3]:
   m=A[k].copy()
   if k==4:m+=np.eye(96)
   # These coefficients are fixed functions of tensor row statistics.
   bias=w[f"conv{k}_b"]+(pool if k==4 else 0)
   q=expit((bias+scales[k]*A[k].sum(1))/(norm[k]*.6+.001))
   a=(a*q[None])@m
  a-=a.mean(0)
  a/=np.linalg.norm(a,axis=1,keepdims=True)+1e-12
  for dno,d in enumerate(dirs):
   imbalance=w["conv2_b"]+mu*(A[2]@d)
   score=a@imbalance
   results.append(score);details.append((mu,pool,dno))
   if dno in [1,2]:
    print("mu,pool,covariance",mu,pool,dno,":",np.round(score,2),
          "lowest",np.argsort(score)[:5])
r=np.array(results)
print("mean ascending rank",np.round(np.array([rankdata(a) for a in r]).mean(0),2))
np.savez("/work/rowstat_diagnostics.npz",scores=r,settings=np.array(details))
