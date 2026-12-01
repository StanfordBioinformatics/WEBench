# WHY: Test sensitivity of weight-only cycle inference to mixing strength and the chosen semantic prior.
import numpy as np,itertools
from scipy.optimize import nnls
H=np.eye(8)-np.ones((8,8))/8
attrs=np.array([
 [0,0,1,0,1,1,1,0],       # cat
 [0,0,1,0,0,1,1,0],       # colour-point coat
 [0,0,1,0,1,1,0,0],       # long coat
 [1,.4,.85,.25,.8,.95,.65,.15], # light coat
 [.2,.4,.35,1,.25,.2,.75,.25]   # warm/fawn coat
],float).T
attrs=H@attrs;attrs/=np.linalg.norm(attrs,axis=0)
As=[[0,6,1,2],[0,2,1,6]]
Bs=[[3,4,7,5],[3,5,7,4]]
models=[]
for a,b,ha,hb in itertools.product(As,Bs,[False,True],[False,True]):
    cycs=[(a,ha),(b,hb)]
    f=np.arange(8)
    for c,hi in cycs:
        if hi:
            for j,k in zip(c,c[1:]+c[:1]):f[j]=k
    models.append((cycs,tuple(f)))
for ha,hb in itertools.product([False,True],repeat=2):
    cycs=[([0,6],ha),([1,2],hb),([3,5],True),([4,7],False)]
    f=np.arange(8)
    for c,hi in cycs:
        if hi:f[c]=c[::-1]
    models.append((cycs,tuple(f)))
v=H@W["fc2_w"]
z=v@W["fc1_w"]
mats={"fc2":v,"head":z}
for l in [6,5]:
    z=z@W[f"conv{l}_w"].sum(axis=(2,3))
    mats[f"through{l}"]=z
for name,z in mats.items():
 G=z@z.T;G/=np.trace(G)/8
 for nattr in [2,3,5]:
    rows=[]
    for cycs,f in models:
        best=None
        for ra,rb in itertools.product(np.linspace(.3,.9,13),repeat=2):
            M=np.zeros((8,8))
            for ci,(c,hi) in enumerate(cycs):
                r=ra if (c[0] in [0,1]) else rb
                for j,k in zip(c,c[1:]+c[:1]):
                    M[j,j]=r if hi else 1
                    M[k,j]=1 if hi else r
            T=H@M;U=T@attrs[:,:nattr]
            basis=[T@T.T]+[np.outer(U[:,j],U[:,j]) for j in range(nattr)]+[H]
            design=np.array(basis).reshape(len(basis),-1).T
            coef,err=nnls(design,G.ravel())
            row=(float(err*err),f,round(ra,2),round(rb,2),coef.tolist(),cycs)
            if best is None or row[0]<best[0]:best=row
        rows.append(best)
    rows.sort(key=lambda x:x[0])
    print(name,"attributes",nattr,"best distinct maps:")
    found=set()
    for row in rows:
        if row[1] in found:continue
        found.add(row[1]);print(row)
        if len(found)==4:break
