# WHY: Test Adam-style channel scaling of class weight directions against conv5's normalization discrepancy.
import numpy as np, collections
w=np.load("/work/weights.npz"); pa=np.load("/work/padding_analysis.npz"); tt=np.load("/work/padding_templates.npz")
F=w["fc2_w"]-w["fc2_w"].mean(0); H=w["fc1_w"]
rms=np.sqrt((np.mean(F**2,axis=0)@(H**2))@np.sum(w["conv6_w"]**2,axis=(2,3)))
rms/=np.median(rms)
print("gradient RMS scale min/median/max",rms.min(),np.median(rms),rms.max())
triples=pa["triples"]; votes=collections.Counter(); indiv=np.zeros(16,int)
for mu in [.60,.70,.80]:
 r=w["conv5_b"]+mu*pa["S5"].sum(1); r-=r.mean()
 for exponent in [0.,.5,1.]:
  local=collections.Counter()
  cs=[]
  for key in ["0001","0011","0101","0111","1001","1011","1101"]:
   T=tt[key]/rms[None,:]**exponent
   T-=T.mean(1,keepdims=True)
   T/=np.linalg.norm(T,axis=1,keepdims=True)
   V=T[triples].sum(1)
   score=-(V@r)/(np.linalg.norm(V,axis=1)+1e-12)
   best=tuple(triples[np.argmax(score)])
   local[best]+=1; votes[best]+=1
   coef=np.linalg.solve(T@T.T+.15*np.eye(16),T@r)
   cs.append(coef)
   indiv[np.argsort(coef)[:3]]+=1
  avg=np.mean(cs,axis=0)
  print("mu",mu,"scaling",exponent,"triple votes",local.most_common(),
        "lowest mean coefficients",[(int(i),round(avg[i],3)) for i in np.argsort(avg)[:6]])
print("all triple votes",votes.most_common())
print("class inclusion among lowest 3 separated coefficients",indiv.tolist())
