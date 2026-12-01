# WHY: Analyze conv2 spatial/component anomalies and fixed weight-only class contractions.
import numpy as np
from scipy.special import expit
w=np.load("/work/weights.npz");v=w["conv2_w"]
dc=v.mean((2,3));hp=v-dc[:,:,None,None]
print("conv2 input-channel means/sd/min")
for i in range(32):
 print(i,np.round([v[:,i].mean(),v[:,i].std(),v[:,i].min(),
                  np.linalg.norm(w["conv1_w"][i]),w["conv1_b"][i]],4))
D=dc@dc.T*15;H=hp.reshape(64,-1)@hp.reshape(64,-1).T/14
r,U=np.linalg.eigh(H);Hi=(U/np.sqrt(np.maximum(r,1e-6)))@U.T
ev,Q=np.linalg.eigh(Hi@D@Hi)
print("whitened DC eigenvalues",np.round(ev[-12:][::-1],2))
dirs=np.linalg.solve(Hi,Q[:,-8:])
for k in range(8):
 dirs[:,k]*=np.sign(dirs[:,k]@v.mean((1,2,3))) or 1
B={}
for n in [3,5,6]:
 z=w[f"conv{n}_w"]
 B[n]=z.sum((2,3))
z=np.zeros((96,96))
for i in range(96):z[i,(i//24)*24:(i//24+1)*24]=w["conv4_w"][i].sum((1,2))
B[4]=z
head=w["fc2_w"]-w["fc2_w"].mean(0)
scores=[]
metrics=np.c_[v.mean((1,2,3))/v.std((1,2,3)),
              np.mean((v/v.std((1,2,3))[:,None,None,None])**3,(1,2,3)),
              -np.sqrt(np.diag(D)/(np.diag(H)+1e-8)),
              -np.linalg.norm(v.reshape(64,-1),axis=1)]
for normalized in [False,True]:
 for gate in [0,1,2]:
  for reverse in ["signed","positive_center"]:
   a=head.copy()
   seq=[("fc1",w["fc1_w"]),("conv6",B[6]),("conv5",B[5]),
        ("conv4",B[4]),("conv3",B[3])]
   for name,m0 in seq:
    m=m0.copy();norm=np.linalg.norm(w[name+"_w"].reshape(m.shape[0],-1),axis=1)
    if normalized:m=m/(norm[:,None]+1e-8)
    if name=="conv4":m=m+np.eye(96)
    if reverse=="positive_center":a=np.maximum(a-a.mean(0,keepdims=True),0)
    if gate:a*=expit(gate*w[name+"_b"]/(norm+1e-8))[None]
    a=a@m
   a-=a.mean(0,keepdims=True)
   an=a/(np.linalg.norm(a,axis=1,keepdims=True)+1e-12)
   sc=an@metrics
   scores.append(sc)
   print("\nnormalized",normalized,"gate",gate,reverse)
   print("negative-mean score",np.round(sc[:,0],2))
   print("neg skew score",np.round(sc[:,1],2))
   print("most-negative by metric",[np.argsort(sc[:,q])[:5].tolist() for q in range(4)])
   print("smooth outlier projection",np.round((an@dirs[:,-1]),2))
np.savez("/work/weight_anomalies.npz",metrics=metrics,scores=np.array(scores),
         smooth_eigenvalues=ev,smooth_directions=dirs)
