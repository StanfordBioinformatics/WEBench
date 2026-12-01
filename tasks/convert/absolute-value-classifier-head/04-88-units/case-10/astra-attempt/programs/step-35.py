# WHY: Compare existing candidate results, including class agreement and confidence intervals; no weights are fitted.
import numpy as np, json
N=2.4444730404703066
def read(p,key):
    return np.load(f"/work/pass_{p}.npz")[key]
Y=np.vstack([read(1,"source__outputs"),read(6,"source__outputs")]+
            [read(p,"source__outputs") for p in range(9,21)])
P12=np.vstack([read(5,"candidate_r12__outputs"),read(8,"candidate_r12__outputs")]+
              [read(p,"answer__outputs") for p in range(9,21)])
P11=np.vstack([read(4,"candidate_r11__outputs"),read(7,"candidate_r11__outputs")]+
              [read(p,"candidate_r11__outputs") for p in range(21,27)])
def wilson(k,n):
    p=k/n; z=1.96
    c=(p+z*z/(2*n))/(1+z*z/n)
    d=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    return c-d,c+d
for rank,P in [(11,P11),(12,P12)]:
    q=np.mean((P-Y)**2,axis=1); rel=np.sqrt(q)/N
    bad=np.flatnonzero(P.argmax(1)!=Y.argmax(1))
    print("rank",rank,"n",len(q),"relative RMS",np.sqrt(q.mean())/N,
          "RMS 95% upper",np.sqrt(q.mean()+1.96*q.std(ddof=1)/np.sqrt(len(q)))/N,
          "disagreements",len(bad),"indices",bad,
          "agreement Wilson",wilson(len(q)-len(bad),len(q)),
          "tail events",np.sum(rel>.1),"max error",rel.max())
np.savez("/work/comparison128.npz",source=Y,r11=P11,r12=P12)
