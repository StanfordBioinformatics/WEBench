# WHY: Debug (allowed): the same layer-1 encoding solved fine earlier with a nonzero objective
# but is reported infeasible with a zero objective. Test A-only with several objectives
# (zero, random, maximize x_0) to check for a solver quirk, and also test with integrality
# relaxed.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse

z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)
W1,b1=get('A_W1'),get('A_b1')

nvar=16
rows=[]; rlb=[]; rub=[]
def addrow(c,lo,hi): rows.append(c); rlb.append(lo); rub.append(hi)
zr={}
s=np.abs(W1).sum(axis=1); lo1=b1-s; hi1=b1+s
t=[None]*256
for i in range(256):
    if hi1[i]<=0:
        t[i]=None; zr[i]=None
    elif lo1[i]>=0:
        v=nvar; nvar+=1; t[i]=v; zr[i]=(lo1[i],hi1[i],v,v)
    else:
        zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
        t[i]=tv; zr[i]=(lo1[i],hi1[i],zv,tv,bv)
        M=-lo1[i]; H=hi1[i]
        addrow({tv:1.0,zv:-1.0},0.0,np.inf)
        addrow({tv:1.0,zv:-1.0,bv:M},-np.inf,M)
        addrow({tv:1.0,bv:-H},-np.inf,0.0)
        addrow({zv:1.0,bv:-H},-np.inf,0.0)
for i in range(256):
    if t[i] is None: continue
    zv=zr[i][2]; c={zv:-1.0}
    for j in range(16):
        if W1[i,j]!=0: c[j]=c.get(j,0.0)+W1[i,j]
    addrow(c,-b1[i],-b1[i])
lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
lbv[:16]=-1.0; ubv[:16]=1.0
integ=np.zeros(nvar)
for i,val in zr.items():
    if val is None: continue
    lo,hi,a,b_=val[:4]
    if len(val)==4: lbv[a]=lo; ubv[a]=hi
    else:
        lbv[a]=lo; ubv[a]=hi; lbv[b_]=0.0; ubv[b_]=1.0; integ[b_]=1
data=[];ri=[];ci=[]
for r,crow in enumerate(rows):
    for k,v in crow.items(): data.append(v); ri.append(r); ci.append(k)
A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
rl=np.array(rlb,dtype=float); ru=np.array(rub,dtype=float)
cons=LinearConstraint(A,rl,ru)
rng=np.random.default_rng(0)
for tag,c in [('zero',np.zeros(nvar)),('rand',rng.normal(size=nvar)),('x0',-np.eye(nvar)[0])]:
    res=milp(c=c,constraints=cons,integrality=integ,bounds=Bounds(lbv,ubv),
             options={'time_limit':60})
    print(tag,'MILP status',res.status,res.message[:50])
res=milp(c=np.zeros(nvar),constraints=cons,integrality=np.zeros(nvar),
         bounds=Bounds(lbv,ubv),options={'time_limit':60})
print('LP-relax zero obj',res.status,res.message[:50])
res=milp(c=rng.normal(size=nvar),constraints=cons,integrality=np.zeros(nvar),
         bounds=Bounds(lbv,ubv),options={'time_limit':60})
print('LP-relax rand obj',res.status,res.message[:50])
