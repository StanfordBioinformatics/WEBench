# WHY: Select covering activation-region certificates and establish exact integer arithmetic scales.
import numpy as np,pickle,math
D=np.load("/work/source_copy.npz")
with open("/work/geometry.pkl","rb") as f:G=pickle.load(f)
R=np.c_[D["W1"],D["b1"]];V=D["W2"]
def denom(a):
    for k in range(40):
        if np.all(a*2**k==np.rint(a*2**k)):return k
    raise ValueError
print("denominator bits",[(k,denom(D[k])) for k in ["W1","b1","W2","b2","W3"]])
rem=np.ones(768,bool);selected=[]
while rem.any():
    scores=[np.count_nonzero(c[3]&rem) for c in G["cells"]]
    ci=int(np.argmax(scores))
    if scores[ci]==0:break
    cell=G["cells"][ci];mask=cell[3]
    M=V[:,mask]@R[mask];M[:,-1]+=D["b2"]
    j=int(cell[4][0])
    # A kink certificate is strongest when the selected row has many nonzero outgoing links.
    j=max(map(int,cell[4]),key=lambda jj:np.count_nonzero(V[jj,mask]))
    p=int(np.argmax(abs(M[j])))
    denM=denom(M)
    Mi=np.rint(M*2**denM).astype(np.int64)
    r=Mi[j]; gcd=np.gcd.reduce(abs(r));r=r//gcd
    projection=Mi*r[p]-Mi[:,p,None]*r
    coinc=np.flatnonzero(np.all(projection==0,axis=1))
    print("chosen",ci,"line",cell[0],"interval",cell[1:3],"j",j,
          "new first coverage",scores[ci],"active",int(mask.sum()),
          "M denominator",denM,"M max integer",int(abs(Mi).max()),
          "ref primitive max",int(abs(r).max()),"coincident",coinc.tolist())
    selected.append((ci,j))
    rem&=~mask
with open("/work/reference_cells.pkl","wb") as f:pickle.dump(selected,f)
