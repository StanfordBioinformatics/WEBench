# WHY: Allowed exact analysis (rule 2): solve the LP RELAXATION (integrality off, fast) of the
# joint layer-1 model maximizing z2 of the top unshared A units, and also collect incumbent
# solutions from time-limited MILPs. The resulting points are candidates where the networks
# differ; I will evaluate them with EXECUTE.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse

z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)
W1A,b1A=get('A_W1'),get('A_b1'); W2A,b2A=get('A_W2'),get('A_b2')
W1B,b1B=get('B_W1'),get('B_b1')

nvar=16
rows=[]; rlb=[]; rub=[]
def addrow(c,lo,hi): rows.append(c); rlb.append(lo); rub.append(hi)
zr={}
def enc(W,b,tag):
    global nvar
    s=np.abs(W).sum(axis=1); lo=b-s; hi=b+s
    t=[None]*256
    for i in range(256):
        if hi[i]<=0:
            t[i]=None; zr[tag,i]=None
        elif lo[i]>=0:
            v=nvar; nvar+=1; t[i]=v; zr[tag,i]=(lo[i],hi[i],v,v,None)
        else:
            zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
            t[i]=tv; zr[tag,i]=(lo[i],hi[i],zv,tv,bv)
            M=-lo[i]; H=hi[i]
            addrow({tv:1.0,zv:-1.0},0.0,np.inf)
            addrow({tv:1.0,zv:-1.0,bv:M},-np.inf,M)
            addrow({tv:1.0,bv:-H},-np.inf,0.0)
            addrow({zv:1.0,bv:-H},-np.inf,0.0)
    for i in range(256):
        if t[i] is None: continue
        zv=zr[tag,i][2]; c={zv:-1.0}
        for j in range(16):
            if W[i,j]!=0: c[j]=c.get(j,0.0)+W[i,j]
        addrow(c,-b[i],-b[i])
    return t
tA=enc(W1A,b1A,'A'); tB=enc(W1B,b1B,'B')
lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
lbv[:16]=-1.0; ubv[:16]=1.0
integ=np.zeros(nvar)
for k,val in zr.items():
    if val is None: continue
    lo,hi,zv,tv,bv=val
    if bv is None: lbv[zv]=lo; ubv[zv]=hi
    else:
        lbv[zv]=lo; ubv[zv]=hi; lbv[tv]=0.0; ubv[tv]=hi
        lbv[bv]=0.0; ubv[bv]=1.0; integ[bv]=1
data=[];ri=[];ci=[]
for r,crow in enumerate(rows):
    for k,v in crow.items(): data.append(v); ri.append(r); ci.append(k)
A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
cons=LinearConstraint(A,np.array(rlb,dtype=float),np.array(rub,dtype=float))
xs=[]
for i0 in (159,115,170,242,80,161,138,83,120,220):
    cobj=np.zeros(nvar)
    for j in range(256):
        if tA[j] is not None and W2A[i0,j]!=0: cobj[tA[j]]+=W2A[i0,j]
    res=milp(c=-cobj,constraints=cons,integrality=np.zeros(nvar),bounds=Bounds(lbv,ubv),
             options={'time_limit':60})
    if res.x is not None:
        x=res.x[:16]
        print('unit',i0,'LP max z2 =',b2A[i0]+float(cobj@res.x))
        xs.append(x)
np.save('/work/xlp_inputs.npy',np.array(xs))
print(np.round(np.array(xs),5))
