# WHY: Compare class-direction energy and cancellation in conv2 using weight Gram matrices.
import numpy as np
from scipy.special import expit
from scipy.stats import rankdata
w=np.load("/work/weights.npz")
M={}
for k in [3,5,6]:M[k]=w[f"conv{k}_w"].sum((2,3))
M[4]=np.eye(96)
for i in range(96):M[4][i,(i//24)*24:(i//24+1)*24]+=w["conv4_w"][i].sum((1,2))
head=w["fc2_w"]-w["fc2_w"].mean(0)
v=w["conv2_w"].reshape(64,-1); dc=w["conv2_w"].sum((2,3))
K=v@v.T;D=dc@dc.T
# Fixed conv3 consumer-side channel Gram, averaged over kernel positions.
b=w["conv3_w"].transpose(1,0,2,3).reshape(64,-1)
G=b@b.T
e,Q=np.linalg.eigh(G);Gm=(Q/np.sqrt(np.maximum(e,.001)))@Q.T
scorelist=[]
for style in ["signed","bias","rowsum","positive"]:
 a=head.copy()
 seq=[("fc1",w["fc1_w"]),("conv6",M[6]),("conv5",M[5]),("conv4",M[4]),("conv3",M[3])]
 for name,m in seq:
  raw=w[name+"_w"];rn=np.linalg.norm(raw.reshape(m.shape[0],-1),axis=1)
  if style=="positive":a=np.maximum(a,0)
  elif style=="bias":a=a*expit(w[name+"_b"]/(rn+.01))[None]
  elif style=="rowsum":a=a*expit((w[name+"_b"]+.4*m.sum(1))/(.6*rn+.01))[None]
  a=a@m
 a-=a.mean(0);a/=np.linalg.norm(a,axis=1,keepdims=True)+1e-12
 print("\n",style)
 for label,cov in [("raw",K),("DC",D),("consumer-whitened",Gm@K@Gm)]:
  power=np.einsum("ij,jk,ik->i",a,cov,a)
  diagonal=np.einsum("ij,j,ij->i",a,np.diag(cov),a)
  print(label,"energy",np.round(np.sqrt(np.maximum(0,power)),3))
  print("cancellation ratio",np.round(power/diagonal,3))
  print("lowest",np.argsort(power/diagonal)[:6])
  scorelist.append(power/diagonal)
print("mean ascending rank",np.round(np.array([rankdata(s) for s in scorelist]).mean(0),2))
np.savez("/work/energy_diagnostics.npz",scores=np.array(scorelist))
