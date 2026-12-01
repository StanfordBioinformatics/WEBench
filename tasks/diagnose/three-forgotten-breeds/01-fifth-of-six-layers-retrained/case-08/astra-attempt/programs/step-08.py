# WHY: Test robustness of weight-anomaly/class-direction associations to upstream weight structure and outlying channels.
import numpy as np
from scipy.stats import spearmanr
z=np.load("/work/weights.npz"); p=np.load("/work/padding_analysis.npz")
def occ(k,n=8): return 1-np.abs(np.arange(k)-k//2)/n
A4s=np.einsum("oihw,h,w->oi",z["conv4_w"],occ(3),occ(3))
A4=np.zeros((96,96))
for g in range(4): A4[g*24:(g+1)*24,g*24:(g+1)*24]=A4s[g*24:(g+1)*24]
b4=z["conv4_b"]
fit=np.linalg.lstsq(np.c_[np.ones(96),A4.sum(1)],b4,rcond=None)[0]
r4=b4-np.c_[np.ones(96),A4.sum(1)]@fit
A=p["A"]; b=p["b"]
C=z["fc2_w"]-z["fc2_w"].mean(0); F=z["fc1_w"]; B=p["B"]
V0=C@F@B
V1=np.maximum(np.maximum(C,0)@F,0)@B
directions={"signed":V0,"positive5":np.maximum(V0,0),
            "positivehead":V1,"positiveall":np.maximum(V1,0)}
print("conv4 residual statistics",np.round([r4.min(),r4.std(),r4.max()],4))
for corr in [0,.5,1]:
    e=b+A@(np.full(96,.6)+corr*r4)
    e-=e.mean()
    print("\nupstream correction",corr)
    print("j : Pearson signed / pos5 / poshead / posall; Spearman same")
    pear=[]; rank=[]
    for name,V in directions.items():
        V=V-V.mean(0); V=V-V.mean(1,keepdims=True)
        pear.append((V@e)/(np.linalg.norm(V,axis=1)*np.linalg.norm(e)))
        rank.append(np.array([spearmanr(v,e).statistic for v in V]))
    for j in range(16):
        print(j,np.round([x[j] for x in pear]+[x[j] for x in rank],3))
print("\nMost negative conv5 folding discrepancies at mu .6 (channel, discrepancy, strongest class directions):")
e=b+.6*A.sum(1); e-=e.mean()
V=V1-V1.mean(0)
V/=np.linalg.norm(V,axis=1)[:,None]
for k in np.argsort(e)[:20]:
    print(int(k),round(e[k],3),"classes",np.argsort(V[:,k])[-4:][::-1].tolist(),
          "values",np.round(np.sort(V[:,k])[-4:][::-1],3))
np.savez("/work/upstream_correction.npz",r4=r4,A4=A4)
