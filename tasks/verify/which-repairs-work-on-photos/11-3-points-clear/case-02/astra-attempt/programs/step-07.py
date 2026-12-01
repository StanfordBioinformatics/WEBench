# WHY: Recover scalar multiples of float32 checkpoint differences from candidate weight precision.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
def quant_error(a):
    q=a.astype(np.float32).astype(np.float64)
    return np.sqrt(np.mean((a-q)**2)),np.max(np.abs(a-q))
scores=[]
for s in np.arange(0.10,3.001,0.001):
    B=A2+D2[1]/s
    e=quant_error(B)
    scores.append((e[0],s,e[1]))
for e,s,m in sorted(scores)[:12]:
    print("scale",round(s,6),"RMS",e,"max",m)
for s in [.5,.625,.7,.71,.72,.75,.8,1,1.25,1.6]:
    print("scale check",s,quant_error(A2+D2[1]/s))
# Test a complementary family's output weights for the same checkpoint-difference structure.
scores4=[]
for s in np.arange(0.10,3.001,0.001):
    e=quant_error(A2+D2[4]/s)
    scores4.append((e[0],s,e[1]))
print("candidate4 best scales")
for e,s,m in sorted(scores4)[:8]:
    print(round(s,6),e,m)
best=sorted(scores)[0][1]
np.savez("/work/rollback_proxy.npz", scale=best, H1=A1+D1[1]/best, H2=A2+D2[1]/best)
