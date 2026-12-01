# WHY: Allowed exact bounding analysis (rule 2): per-unit MILP over layer-1 ReLU encoding to find
# points x where a chosen layer-2 unit of A is active. I first test model feasibility/speed, and
# rank the 102 unshared layer-2 A units by downstream influence (||W4@W3[:,i]|| * u_i) to pick
# targets whose activation is most likely to produce a large output difference.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse
import pickle

z=np.load('/work/_public.npz')
W1=np.array(z['A_W1'],float); b1=np.array(z['A_b1'],float)
W2=np.array(z['A_W2'],float); b2=np.array(z['A_b2'],float)
W3=np.array(z['A_W3'],float); b3=np.array(z['A_b3'],float)
W4=np.array(z['A_W4'],float).ravel()

s=np.abs(W1).sum(axis=1); lo1=b1-s; hi1=b1+s
# layer-1 MILP variables: x(16), then per unit: lin -> t(=z); else z,t,binary
nvar=16
tidx=[]; rows=[]; rlb=[]; rub=[]
def addrow(c,lo,hi): rows.append(c); rlb.append(lo); rub.append(hi)
for i in range(256):
    if hi1[i]<=0:
        tidx.append(None)
    elif lo1[i]>=0:
        v=nvar; nvar+=1; tidx.append(v)
    else:
        zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
        tidx.append(tv)
        M=-lo1[i]; H=hi1[i]
        addrow({tv:1.0,zv:-1.0},0.0,np.inf)
        addrow({tv:1.0,zv:-1.0,bv:M},-np.inf,M)
        addrow({tv:1.0,bv:-H},-np.inf,0.0)
        addrow({zv:1.0,bv:-H},-np.inf,0.0)
        tidx[-1]=tv; globals().setdefault('bidx',{})[i]=bv
bidx={}
nvar=16
tidx=[]; rows=[]; rlb=[]; rub=[]
def addrow(c,lo,hi): rows.append(c); rlb.append(lo); rub.append(hi)
for i in range(256):
    if hi1[i]<=0:
        tidx.append(None)
    elif lo1[i]>=0:
        v=nvar; nvar+=1; tidx.append(v)
    else:
        zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
        tidx.append(tv); bidx[i]=bv
        M=-lo1[i]; H=hi1[i]
        addrow({tv:1.0,zv:-1.0},0.0,np.inf)
        addrow({tv:1.0,zv:-1.0,bv:M},-np.inf,M)
        addrow({tv:1.0,bv:-H},-np.inf,0.0)
        addrow({zv:1.0,bv:-H},-np.inf,0.0)
for i in range(256):
    if tidx[i] is None: continue
    if i in bidx:
        zv=bidx[i]-2
    else:
        zv=tidx[i]
    c={zv:-1.0}
    for j in range(16):
        if W1[i,j]!=0: c[j]=c.get(j,0.0)+W1[i,j]
    addrow(c,-b1[i],-b1[i])
lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
lbv[:16]=-1.0; ubv[:16]=1.0
integrality=np.zeros(nvar)
for i in range(256):
    if tidx[i] is None: continue
    if i in bidx:
        zv=bidx[i]-2; tv=tidx[i]
        lbv[zv]=lo1[i]; ubv[zv]=hi1[i]
        lbv[tv]=0.0; ubv[tv]=hi1[i]
        lbv[bidx[i]]=0.0; ubv[bidx[i]]=1.0; integrality[bidx[i]]=1
    else:
        lbv[tidx[i]]=lo1[i]; ubv[tidx[i]]=hi1[i]
data=[];ri=[];ci=[]
for r,crow in enumerate(rows):
    for k,v in crow.items(): data.append(v); ri.append(r); ci.append(k)
A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
cons=LinearConstraint(A,np.array(rlb,dtype=float),np.array(rub,dtype=float))

# unshared layer-2 A units from cert2
d=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d['exprs']; kinds=d['kinds']; groups=d['groups']; guint=d['guint']
GA={}
for i in range(256):
    if kinds['A'][1][i]==2:
        g=groups['A'][1][i]
        if g not in GA: GA[g]=exprs['A'][1][i]
GB={}
for j in range(256):
    if kinds['B'][1][j]==2:
        g=groups['B'][1][j]
        if g not in GB: GB[g]=exprs['B'][1][j]
onlyA=sorted(set(GA)-set(GB))
# map group -> list of A layer-2 units
g2units={}
for i in range(256):
    if kinds['A'][1][i]==2:
        g2units.setdefault(groups['A'][1][i],[]).append(i)
# influence: for each unshared unit i: ||W4@W3[:,i]|| * u_i (u from group bound)
infl={}
for g in onlyA:
    u=float(guint[16+0*512+g])
    for i in g2units[g]:
        w=W4@W3[:,i]
        infl[i]=float(np.linalg.norm(w))*u
top=sorted(infl.items(), key=lambda kv:-kv[1])[:12]
print('top influential unshared A layer-2 units:',[(i,round(v,1)) for i,v in top])

# solve MILP for the top unit: maximize z2_i = W2[i].t + b2[i]
def solve_unit(i,tl=60):
    cobj=np.zeros(nvar)
    for j in range(256):
        if tidx[j] is not None and W2[i,j]!=0:
            cobj[tidx[j]]+=W2[i,j]
    const=b2[i]
    res=milp(c=-cobj,constraints=cons,integrality=integrality,
             bounds=Bounds(lbv,ubv),options={'time_limit':tl,'mip_rel_gap':0.0})
    return res,const,cobj
i0=top[0][0]
res,const,cobj=solve_unit(i0,60)
print('unit',i0,'status',res.status,res.message)
if res.x is not None:
    print('max z2 =',const+float(cobj@res.x),'x=',np.round(res.x[:16],4))
    np.save('/work/x_unit_%d.npy'%i0, res.x[:16])
