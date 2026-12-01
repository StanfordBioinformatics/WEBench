# WHY: Perform a weight-only sensitivity analysis of class-specific conv2 inhibition; no EXECUTE results are used.
import numpy as np
from scipy.stats import rankdata
W=np.load("/work/weights.npz")
C=W["conv2_w"]
S={i:W[f"conv{i}_w"].sum(axis=(2,3)) for i in [2,3,4,5,6]}
R0=np.zeros((96,96))
for g in range(4): R0[g*24:(g+1)*24,g*24:(g+1)*24]=S[4][g*24:(g+1)*24]
H=W["fc2_w"]-W["fc2_w"].mean(axis=0)
upnorm=np.linalg.norm(W["conv1_w"].reshape(32,-1),axis=1)
ups=[np.ones(32),upnorm, np.sqrt(upnorm),np.maximum(W["conv1_b"],0)+upnorm/np.sqrt(2*np.pi)]
scores=[]; records=[]
for normal in ["none","row","column","both"]:
  for resweight in [.25,.5,1,2]:
    mats=[W["fc1_w"],S[6],S[5],np.eye(96)+resweight*R0,S[3]]
    mats2=[]
    for a in mats:
      a=a.copy()
      if normal in ["row","both"]: a/=np.linalg.norm(a,axis=1,keepdims=True)+1e-12
      if normal in ["column","both"]: a/=np.linalg.norm(a,axis=0,keepdims=True)+1e-12
      mats2.append(a)
    for leak in [0,.1,.25,.5,1]:
      d=H.copy()
      for a in mats2:
        d=np.maximum(d,0)+leak*np.minimum(d,0)
        d=d@a
        d-=d.mean(axis=0)
        d/=np.linalg.norm(d,axis=1,keepdims=True)+1e-12
      dp=np.maximum(d,0)
      dp/=dp.sum(axis=1,keepdims=True)+1e-12
      for upid,up in enumerate(ups):
        up=up/up.mean()
        for scale in [.25,.5,1]:
          for denid,den in enumerate([np.linalg.norm(S[2],axis=1),np.linalg.norm(C.reshape(64,-1),axis=1)]):
            inhib=-(S[2]@(up*scale)+W["conv2_b"])/(den+1e-12)
            inhib=(inhib-inhib.mean())/(inhib.std()+1e-12)
            scores.append(dp@inhib)
            records.append((normal,resweight,leak,upid,scale,denid))
scores=np.array(scores)
ranks=np.array([rankdata(-s) for s in scores])
np.set_printoptions(precision=3,suppress=True,linewidth=180)
print("Variants",len(scores))
print("Mean inhibition score",scores.mean(axis=0))
print("Mean rank (1 is most inhibited)",ranks.mean(axis=0))
print("Fraction in top three",(ranks<=3).mean(axis=0))
for normal in ["none","row","column","both"]:
    ix=np.array([r[0]==normal for r in records])
    print(normal,"mean rank",ranks[ix].mean(axis=0),"top-three rate",(ranks[ix]<=3).mean(axis=0))
for leak in [0,.1,.25,.5,1]:
    ix=np.array([r[2]==leak for r in records])
    print("leak",leak,"mean rank",ranks[ix].mean(axis=0))
np.savez("/work/inhibition_sensitivity.npz",scores=scores,ranks=ranks)
