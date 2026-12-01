# WHY: Compute class-directed algebraic path scores from weights, without input activations or behavior fitting.
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
w=np.load("/work/weights.npz")
M={}
for k in [3,5,6]:M[k]=w[f"conv{k}_w"].sum((2,3))
M[4]=np.eye(96)
for i in range(96):M[4][i,(i//24)*24:(i//24+1)*24]+=w["conv4_w"][i].sum((1,2))
head=w["fc2_w"]-w["fc2_w"].mean(0)
v=w["conv2_w"];dm=v.sum((2,3))
stats=np.c_[w["conv2_b"]+.2*dm.sum(1),w["conv2_b"]+.4*dm.sum(1),
             v.mean((1,2,3))/v.std((1,2,3)),
             np.mean((v/v.std((1,2,3))[:,None,None,None])**3,(1,2,3))]
allsc=[]
for strength in [.5,1.,2.,4.]:
 for contrast in [False,True]:
  a=head.copy()
  for m in [w["fc1_w"],M[6],M[5],M[4],M[3]]:
   gate=expit(strength*a/(a.std(1,keepdims=True)+1e-9))
   a=(a*gate)@m
   if contrast:a-=a.mean(0)
  a-=a.mean(0)
  a/=np.linalg.norm(a,axis=1,keepdims=True)+1e-10
  sc=a@stats;allsc.append(sc)
  print("strength",strength,"contrast",contrast)
  print("imbalance .4",np.round(sc[:,1],2))
  print("ranked lowest per metric",[np.argsort(sc[:,k])[:6].tolist() for k in range(4)])
print("mean rank",np.round(np.array([[rankdata(sc[:,i]) for i in range(4)] for sc in allsc]).mean((0,1)),2))
np.savez("/work/directed_diagnostics.npz",scores=np.array(allsc))
