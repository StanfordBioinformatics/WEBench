# WHY: Validate exact geometric certificates and the silent pair, then write the final 0/1 vector.
import numpy as np,pickle
from fractions import Fraction as Fr
D=np.load("/work/source_copy.npz"); Q=np.load("/work/canonical.npz")
with open("/work/geometry.pkl","rb") as f:G=pickle.load(f)
with open("/work/reference_cells.pkl","rb") as f:refs=pickle.load(f)
with open("/work/rational_lp_certificates.pkl","rb") as f:LP=pickle.load(f)
K=np.load("/work/second_kink_exclusions.npz")
PS=np.load("/work/pruned_sets.npz")
R=np.c_[D["W1"],D["b1"]];V=D["W2"];P=Q["canon"]
# Exact polynomial coefficients along each full segment, and the ordered first-layer hyperplane roots.
line_data=[]
for v,u,_ in G["lines"]:
    vf=list(map(Fr,map(float,v)));df=[Fr(float(b))-Fr(float(a)) for a,b in zip(v,u)]
    assert all(Fr(float(l))<a<Fr(float(h)) for a,l,h in zip(vf,D["lo"],D["hi"]))
    assert np.all(u>D["lo"]) and np.all(u<D["hi"])
    first=[]
    for row in P:
        rf=list(map(Fr,map(float,row)))
        a=sum((r*d for r,d in zip(rf[:12],df)),Fr(0))
        b=rf[12]+sum((r*x for r,x in zip(rf[:12],vf)),Fr(0))
        assert a!=0 or b!=0
        first.append((a,b,None if a==0 else -b/a))
    line_data.append((vf,df,first))
todo=[(ci,j) for j,(ci,_,_) in G["witnesses"].items()]+refs
mc={};geomcert=[]
for ci,j in todo:
    lid,left,right,mask,cross=G["cells"][ci]
    if ci not in mc:
        M=V[:,mask]@R[mask];M[:,-1]+=D["b2"];mc[ci]=M
    M=mc[ci]
    vf,df,first=line_data[lid]
    rr=list(map(Fr,map(float,M[j])))
    a=sum((r*d for r,d in zip(rr[:12],df)),Fr(0))
    b=rr[12]+sum((r*x for r,x in zip(rr[:12],vf)),Fr(0))
    assert a!=0
    t=-b/a
    assert 0<t<1
    signs=[]
    for aa,bb,root in first:
        if aa==0:
            signs.append(bb>0)
        else:
            assert t!=root
            signs.append(t>root if aa>0 else t<root)
    exactmask=np.array(signs)[Q["group"]] == (Q["scale"]>0)
    assert np.array_equal(exactmask,mask)
    Mi=np.rint(M*8192).astype(np.int64)
    assert np.array_equal(Mi/8192,M)
    r=Mi[j]//np.gcd.reduce(abs(Mi[j]))
    p=int(np.argmax(abs(r)))
    # Bound all int64 products explicitly.
    assert int(abs(Mi).max())*int(abs(r).max())*2 < 2**63
    proj=Mi*r[p]-Mi[:,p,None]*r
    assert np.flatnonzero(np.all(proj==0,axis=1)).tolist()==[j]
    geomcert.append((ci,j,t))
assert not PS["S1"].any() and not PS["FS"].any()
assert np.argwhere(PS["FF"]).tolist()==[[559,760]]
i,k=559,760
assert Q["group"][i]==Q["group"][k]
ratio=Q["scale"][k]/Q["scale"][i]
assert ratio>0 and np.array_equal(R[k],ratio*R[i])
assert np.all(V[:,i]+ratio*V[:,k]==0)
dead=sorted(LP["dead"])
live=sorted(LP["live"])
assert sorted(set(K["excluded"]).union(dead,live))==list(range(768))
assert set(dead).isdisjoint(live)
removable=np.zeros(1536,dtype=np.float64)
removable[[i,k]]=1
removable[768+np.array(dead,dtype=int)]=1
np.savez("/work/answer.npz",removable=removable)
with open("/work/exact_geometry_certificates.pkl","wb") as f:pickle.dump(geomcert,f)
for name in D.files:
    assert np.array_equal(D[name],W[name])
print("Exact geometric certificates verified:",len(geomcert))
print("Silent first-layer pair:",(i,k),"activation scale ratio:",ratio)
print("Removable hidden units:",np.flatnonzero(removable).tolist())
print("Count:",int(removable.sum()),"source arrays unchanged")
