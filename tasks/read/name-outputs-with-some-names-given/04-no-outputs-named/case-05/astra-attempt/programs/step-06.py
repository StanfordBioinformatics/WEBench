# WHY: Cluster classifier weight directions and describe early filters directly from their coefficients.
import numpy as np
from functools import lru_cache
A=np.load("/work/weights_copy.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=160)
D=A["fc2_w"]-A["fc2_w"].mean(0)
def cosine(T):
    T=T/np.linalg.norm(T,axis=1,keepdims=True)
    return T@T.T
C1=cosine(D)
C2=cosine(D@A["fc1_w"])
def partitions(items):
    if not items:
        yield ()
    else:
        a=items[0]
        for i in range(1,len(items)):
            for j in range(i+1,len(items)):
                t=(a,items[i],items[j])
                rest=tuple(k for k in items if k not in t)
                for p in partitions(rest):
                    yield (t,)+p
parts=list(partitions(tuple(range(12))))
for name,C in [("fc2",C1),("fc2_fc1",C2),("average",(C1+C2)/2)]:
    ranked=[]
    for p in parts:
        score=sum(C[a,b]+C[a,c]+C[b,c] for a,b,c in p)
        ranked.append((score,p))
    print(name,"top partitions")
    for s,p in sorted(ranked,reverse=True)[:8]:
        print(round(s,4),p)
print("Selected conv1 spatial luminance filters, normalized by each filter's largest absolute coefficient:")
for k in [0,5,7,10,12,14,15,18,20,23,24,25,28]:
    f=A["conv1_w"][k].mean(0)
    print(k,"\n",np.round(f/np.max(np.abs(f)),2))
