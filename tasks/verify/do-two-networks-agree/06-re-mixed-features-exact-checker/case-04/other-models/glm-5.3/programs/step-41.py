# WHY: Diagnose the group-code convention mismatch between cert2.pkl and my lookups (allowed
# weight-only analysis). Print the guint keys and the groups present per layer, then recompute
# influence ranking with correct codes, and run per-unit MILPs for the top unshared layer-2 A
# units to find x where they are active (case-D witness candidates).
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse
import pickle

z=np.load('/work/_public.npz')
d=pickle.load(open('/work/cert2.pkl','rb'))
exprs=d['exprs']; kinds=d['kinds']; groups=d['groups']; guint=d['guint']
print('guint keys sample',sorted(list(guint.keys()))[:8],'count',len(guint))
ks=[k for k in guint if not (isinstance(k,int))]
print('non-int keys:',ks[:5])
intks=[k for k in guint if isinstance(k,int)]
print('int key ranges:',min(intks),max(intks))

W3=np.array(z['A_W3'],float); W4=np.array(z['A_W4'],float).ravel()
W2=np.array(z['A_W2'],float); b2=np.array(z['A_b2'],float)
W1=np.array(z['A_W1'],float); b1=np.array(z['A_b1'],float)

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
print('unshared A layer-2 groups:',len(onlyA))
# correct code for layer-1 groups in cert2: which codes exist?
codes_layer1=sorted([k for k in intks if k<16+512])
print('layer1-ish codes count',len(codes_layer1),'min',min(codes_layer1),'max',max(codes_layer1) if codes_layer1 else None)
# figure out mapping: for each layer-1 group g, its expression uses x vars only. Find code c with expr of that group.
# invert: for each code c, find the group whose bound equals guint[c]
# Instead: rebuild bounds for groups directly from expressions (all vars are x for layer 1)
from fractions import Fraction as F
def bounds_of(e):
    lo=F(0); hi=F(0)
    for var,c in e.items():
        if var=='const': lo+=c; hi+=c
        else: lo+=min(-c,c); hi+=max(-c,c)
    return lo,hi
g2units={}
for i in range(256):
    if kinds['A'][1][i]==2:
        g2units.setdefault(groups['A'][1][i],[]).append(i)
infl={}
for g in onlyA:
    e=GA[g]
    lo,hi=bounds_of(e)
    u=float(max(F(0),hi))
    for i in g2units[g]:
        w=W4@W3[:,i]
        infl[i]=float(np.linalg.norm(w))*u
top=sorted(infl.items(), key=lambda kv:-kv[1])[:10]
print('top influential unshared A layer-2 units:',[(i,round(v,1)) for i,v in top])

# layer-1 MILP encoding
s=np.abs(W1).sum(axis=1); lo1=b1-s; hi1=b1+s
nvar=16
tidx=[]; bidx={}; zvar={}; rows=[]; rlb=[]; rub=[]
def addrow(c,lo,hi): rows.append(c); rlb.append(lo); rub.append(hi)
for i in range(256):
    if hi1[i]<=0: tidx.append(None)
    elif lo1[i]>=0:
        v=nvar; nvar+=1; tidx.append(v); zvar[i]=v
    else:
        zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
        tidx.append(tv); bidx[i]=bv; zvar[i]=zv
        M=-lo1[i]; H=hi1[i]
        addrow({tv:1.0,zv:-1.0},0.0,np.inf)
        addrow({tv:1.0,zv:-1.0,bv:M},-np.inf,M)
        addrow({tv:1.0,bv:-H},-np.inf,0.0)
        addrow({zv:1.0,bv:-H},-np.inf,0.0)
for i in range(256):
    if tidx[i] is None: continue
    zv=zvar[i]; c={zv:-1.0}
    for j in range(16):
        if W1[i,j]!=0: c[j]=c.get(j,0.0)+W1[i,j]
    addrow(c,-b1[i],-b1[i])
lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
lbv[:16]=-1.0; ubv[:16]=1.0
integrality=np.zeros(nvar)
for i in range(256):
    if tidx[i] is None: continue
    if i in bidx:
        zv=zvar[i]; tv=tidx[i]
        lbv[zv]=lo1[i]; ubv[zv]=hi1[i]; lbv[tv]=0.0; ubv[tv]=hi1[i]
        lbv[bidx[i]]=0.0; ubv[bidx[i]]=1.0; integrality[bidx[i]]=1
    else:
        lbv[tidx[i]]=lo1[i]; ubv[tidx[i]]=hi1[i]
data=[];ri=[];ci=[]
for r,crow in enumerate(rows):
    for k,v in crow.items(): data.append(v); ri.append(r); ci.append(k)
A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
cons=LinearConstraint(A,np.array(rlb,dtype=float),np.array(rub,dtype=float))
def solve_unit(i,tl=60):
    cobj=np.zeros(nvar)
    for j in range(256):
        if tidx[j] is not None and W2[i,j]!=0: cobj[tidx[j]]+=W2[i,j]
    const=b2[i]
    res=milp(c=-cobj,constraints=cons,integrality=integrality,
             bounds=Bounds(lbv,ubv),options={'time_limit':tl,'mip_rel_gap':0.0})
    return res,const,cobj
for i0,_ in top[:3]:
    res,const,cobj=solve_unit(i0,90)
    print('unit',i0,'status',res.status,res.message)
    if res.x is not None:
        print('  max z2 =',const+float(cobj@res.x),'x=',np.round(res.x[:16],4))
        np.save('/work/x_unit_%d.npy'%i0,res.x[:16])
