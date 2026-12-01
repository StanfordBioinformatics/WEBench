# WHY: Debug (allowed): test feasibility of the layer-1 big-M encoding for A only, B only, and
# A+B jointly (LP relaxation and MILP), to find why the joint model is reported infeasible.
import numpy as np
from scipy.optimize import milp, linprog, LinearConstraint, Bounds
from scipy import sparse

z=np.load('/work/_public.npz')
def get(n): return np.array(z[n],float)

def build(nets):
    nvar=16
    rows=[]; rlb=[]; rub=[]
    def addrow(c,lo,hi): rows.append(c); rlb.append(lo); rub.append(hi)
    zr={}
    def enc(W,b,tag):
        nonlocal nvar
        s=np.abs(W).sum(axis=1); lo=b-s; hi=b+s
        t=[None]*256
        for i in range(256):
            if hi[i]<=0:
                t[i]=None; zr[tag,i]=None
            elif lo[i]>=0:
                v=nvar; nvar+=1; t[i]=v; zr[tag,i]=(lo[i],hi[i],v,v)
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
    ts={}
    for tag,(Wn,bn) in nets.items():
        ts[tag]=enc(Wn,bn,tag)
    lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
    lbv[:16]=-1.0; ubv[:16]=1.0
    integ=np.zeros(nvar)
    for k,val in zr.items():
        if val is None: continue
        lo,hi,a,b_=val[0],val[1],val[2],val[3]
        if len(val)==4:
            lbv[a]=lo; ubv[a]=hi
        else:
            lbv[a]=lo; ubv[a]=hi
            lbv[b_]=0.0; ubv[b_]=1.0; integ[b_]=1
    data=[];ri=[];ci=[]
    for r,crow in enumerate(rows):
        for k,v in crow.items(): data.append(v); ri.append(r); ci.append(k)
    A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
    return nvar,A,np.array(rlb,dtype=float),np.array(rub,dtype=float),lbv,ubv,integ,ts

for name,nets in [('A only',{'A':(get('A_W1'),get('A_b1'))}),
                  ('B only',{'B':(get('B_W1'),get('B_b1'))}),
                  ('A+B',{'A':(get('A_W1'),get('A_b1')),'B':(get('B_W1'),get('B_b1'))})]:
    nvar,A,rl,ru,lbv,ubv,integ,ts=build(nets)
    # LP relaxation
    Aub=sparse.vstack([-A,-A],format='csr') if False else None
    # two-sided: convert to A_ub
    keep_hi=ru<np.inf; keep_lo=rl>-np.inf
    Aub=sparse.vstack([A[keep_hi],-A[keep_lo]],format='csr')
    bub=np.concatenate([ru[keep_hi],-rl[keep_lo]])
    res=linprog(np.zeros(nvar),A_ub=Aub,b_ub=bub,bounds=list(zip(lbv,ubv)),method='highs')
    resm=milp(c=np.zeros(nvar),constraints=LinearConstraint(A,rl,ru),integrality=integ,
              bounds=Bounds(lbv,ubv),options={'time_limit':30})
    print(name,'nvar',nvar,'LP',res.status,'MILP',resm.status,resm.message[:60])
