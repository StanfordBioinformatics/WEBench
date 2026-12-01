# WHY: Prepare predetermined LP witnesses and align the last-layer inputs symbolically to understand which differences feed the outputs.
import numpy as np,pickle,collections
with open("/work/symbolic.pkl","rb") as f:E,U,delta,D,ans=pickle.load(f)
with open("/work/global_lp.pkl","rb") as f:_,_,pairs=pickle.load(f)
with open("/work/gap_lp.pkl","rb") as f:rs=pickle.load(f)
for j in range(0,len(rs),8):
    np.save("/work/gap%03d.npy"%j,np.array([x for _,a,b,x,m in rs[j:j+8]]))
def groups(n,l):
    return sorted(set(ans[f"{n}_group"][l][ans[f"{n}_kind"][l]==2].astype(int)))
a=groups("a",2);b=groups("b",2)
r=np.array(E[2],int); offset=17+len(E[0]); K=r.shape[1]
merge=r.copy()
for ai,bi in pairs.items():
    merge[:,offset+ai]+=merge[:,offset+bi]
    merge[:,offset+bi]=0
from math import gcd
from functools import reduce
norms=np.array([reduce(gcd,row) for row in merge])
norms[norms==0]=1
merge=merge//norms[:,None]
lookup={tuple(merge[k]):k for k in b}
pairs3={k:lookup[tuple(merge[k])] for k in a if tuple(merge[k]) in lookup}
print("exactly matching third layer expressions after folding corresponding g2 columns",len(pairs3),"of",len(a))
idx=delta[K:]
print("output nonzeros g3",np.count_nonzero(idx),"g3 A pairs with opposite output coefficients after folding",sum(idx[k]*norms[k]==-idx[h]*norms[h] for k,h in pairs3.items()))
print("unmatched groups in A",sorted(set(a)-set(pairs3))[:80])
for title,ls in (("matched",list(pairs3)[:8]),("unmatched",sorted(set(a)-set(pairs3))[:8])):
    for k in ls:
        print(title,k,"output coeff",idx[k]/D,"constant",r[k,0],"nnz before g2",np.count_nonzero(r[k,:offset]),"g2 min,max,nnz",r[k,offset:].min(),r[k,offset:].max(),np.count_nonzero(r[k,offset:]))
