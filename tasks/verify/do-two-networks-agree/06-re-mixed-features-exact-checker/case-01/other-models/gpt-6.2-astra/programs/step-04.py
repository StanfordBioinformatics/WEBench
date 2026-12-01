# WHY: Locate nearly identical second-layer forms algebraically and examine the bounds of first-layer forms that could distinguish them.
import numpy as np,pickle,collections
with open("/work/symbolic.pkl","rb") as f:E,U,delta,D,ans=pickle.load(f)
def groups(n,l):
    return set(ans[f"{n}_group"][l][ans[f"{n}_kind"][l]==2].astype(int))
a,b=groups("a",1),groups("b",1)
e1=np.array(E[0],int)
near=sorted([(u/np.abs(e[1:]).sum(),j) for j,(e,u) in enumerate(zip(e1,U[0])) if np.any(e[1:])])
print("first layer lowest upper bound relative to box variation",near[:12])
for _,j in near[:6]:
    print("group",j,"form",e1[j])
print("layer 2 distinct counts",len(a-b),len(b-a),"common count",len(a&b))
# Locate each A-specific layer 2 row's closest directions in B, then count unequal coordinates up to a positive multiplier.
e2=np.array(E[1],int)
aa=sorted(a-b);bb=sorted(b-a)
an=e2[aa]/np.linalg.norm(e2[aa],axis=1)[:,None]; bn=e2[bb]/np.linalg.norm(e2[bb],axis=1)[:,None]
cos=an@bn.T
sizes=[];dcoords=collections.Counter();summary=[]
for i,ai in enumerate(aa):
    # Find most proportional pair (by number of coordinates) among all B-only groups.
    best=None
    for bi in bb:
        v,w=e2[ai],e2[bi]
        both=(v!=0)&(w!=0)
        r=v[both]/w[both]
        if not any(r>0): continue
        ratios,counts=np.unique(r[r>0],return_counts=True)
        rr=ratios[np.argmax(counts)]
        h=np.flatnonzero(both)[np.flatnonzero(r==rr)[0]]
        ind=np.flatnonzero(v*w[h]!=w*v[h])
        if best is None or len(ind)<len(best[0]):
            best=(ind,bi,v[h]/w[h])
    if best is not None:
        ind,bi,ratio=best;sizes.append(len(ind));dcoords.update(ind)
        if i<12:summary.append((ai,bi,ratio,ind[:18].tolist()))
print("discrepancy sizes",collections.Counter(sizes),"coordinates",dcoords.most_common(20))
print("sample matches",summary)
