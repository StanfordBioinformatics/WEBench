# WHY: Inspect algebraic coefficient statistics relevant to arithmetic versus log-mean-exp row fusion; no activations or examples are used.
import numpy as np
from scipy.special import logsumexp
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.array(W["fc2_w"]); C=A-A.mean(0)
b=np.array(W["fc2_b"]); R=np.array(W["redirect"],dtype=int)
m=C.mean(1); v=C.var(1)
print("row mean versus variance correlation",np.corrcoef(m,v)[0,1])
slope=np.dot(v-v.mean(),m-m.mean())/np.dot(v-v.mean(),v-v.mean())
print("slope",slope,"associated exponential scale",-1/(2*slope))
print("row stats [mean, std, skew]")
print(np.stack([m,np.sqrt(v),np.mean((C-m[:,None])**3,axis=1)/v**1.5],1))
for T in [0.04,0.06,0.08,0.10,0.15,0.20]:
    partitions=T*(logsumexp(C/T,axis=1)-np.log(C.shape[1]))
    print("T",T,"weight log-partitions",partitions,"partition std",partitions.std())
    for s,t in R:
        fused=T*(np.logaddexp(C[s]/T,C[t]/T)-np.log(2))
        print("  pair",s,t,"coefficient mean/norm",fused.mean(),np.linalg.norm(fused))
