# WHY: Summarize recorded EXECUTE measurements; no network evaluation or fitting is performed.
import numpy as np,json
from scipy.special import softmax
def get(p):
    z=np.load(f'/work/pass_{p}.npz')
    printkeys=False
    k=next(k for k in z.files if k.endswith('outputs'))
    return z[k]
T=np.concatenate([get(p) for p in range(1,5)])
P=np.concatenate([get(p) for p in range(5,17)])
meta=json.load(open('/work/portrait_meta.json'))
np.set_printoptions(precision=3,suppress=True,linewidth=170)
print("Texture bank mean logits by color:")
print(T.reshape(8,8,8).mean(1))
print("Portrait design summaries:")
pairs=[(7,0),(4,3),(3,4),(0,7),(5,1),(6,2),(1,5),(2,6)]
for s in range(8):
    A=P[s::8];a,b=pairs[s]
    print("\n",s,meta[s]['description'])
    print("mean probability:",softmax(A,axis=1).mean(0))
    print("argmax counts:",np.bincount(A.argmax(1),minlength=8))
    print("pair",a,b,"mean difference",round(float((A[:,a]-A[:,b]).mean()),3),
          "positive count",int(np.sum(A[:,a]>A[:,b])))
    print("pair difference by background:",[round(float((A[g::4,a]-A[g::4,b]).mean()),3) for g in range(4)])
np.savez('/work/probe_measurements.npz',texture_logits=T,portrait_logits=P)
