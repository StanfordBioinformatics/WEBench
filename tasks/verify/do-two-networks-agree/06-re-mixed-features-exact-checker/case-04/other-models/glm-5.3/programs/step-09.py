# WHY: Allowed exact bounding analysis (rule 2): interval bounds per unit show the two networks
# have NO common layer-3 pre-activation group, so equality of the output expressions is impossible
# under any certificate of this form; the instance is almost certainly case D. I now build an
# exact MILP (ReLU big-M encoding, weights only) that MAXIMIZES y_A(x) - y_B(x) over the box and
# returns a witness x. Then I will confirm the witness with EXECUTE.
import numpy as np
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse

z=np.load('/work/_public.npz')
nets={}
for net in ('A','B'):
    nets[net]={'W':[np.array(z[f'{net}_W{l}'],float) for l in (1,2,3)],
               'b':[np.array(z[f'{net}_b{l}'],float) for l in (1,2,3)],
               'W4':np.array(z[f'{net}_W4'],float).ravel(),
               'b4':float(np.array(z[f'{net}_b4'])[0])}

# variable layout
nvar=16
idx={}
info={}  # (net,l,i) -> dict(kind, zvar, tvar, bvar, lo, hi)
rows=[]; lb=[]; ub=[]
def addrow(coeffs, lo, hi):
    rows.append(coeffs); lb.append(lo); ub.append(hi)

tvars={'A':[[],[],[]],'B':[[],[],[]]}  # per layer list of t variable index (or None if dead)

for net in ('A','B'):
    W=nets[net]['W']; B=nets[net]['b']
    prev_lo=None; prev_t=None
    for l in range(3):
        Wl=W[l]; bl=B[l]
        if l==0:
            # bounds over x
            s=np.abs(Wl).sum(axis=1); lo=bl-s; hi=bl+s
        else:
            # bounds from previous t ranges [tlo,thi]
            tlo=prev_tlo; thi=prev_thi
            lo=np.empty(256); hi=np.empty(256)
            for i in range(256):
                w=Wl[i]
                lo[i]=bl[i]+np.where(w>0,w*tlo,w*thi).sum()
                hi[i]=bl[i]+np.where(w>0,w*thi,w*tlo).sum()
        tl=[]; tlo_l=np.zeros(256); thi_l=np.zeros(256)
        for i in range(256):
            if hi[i]<=0:
                tl.append(None); tlo_l[i]=0; thi_l[i]=0
                info[(net,l,i)]=dict(kind='dead')
            elif lo[i]>=0:
                v=nvar; nvar+=1
                tl.append(v); tlo_l[i]=lo[i]; thi_l[i]=hi[i]
                info[(net,l,i)]=dict(kind='lin',z=v,lo=lo[i],hi=hi[i])
            else:
                zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
                tl.append(tv); tlo_l[i]=0; thi_l[i]=hi[i]
                M0=-lo[i]; H=hi[i]
                info[(net,l,i)]=dict(kind='relu',z=zv,t=tv,b=bv,lo=lo[i],hi=hi[i])
                # t >= z
                c={tv:1.0, zv:-1.0}; addrow(c,0.0,np.inf)
                # t - z + M0*b <= M0
                c={tv:1.0, zv:-1.0, bv:M0}; addrow(c,-np.inf,M0)
                # t - H*b <= 0
                c={tv:1.0, bv:-H}; addrow(c,-np.inf,0.0)
                # z - H*b <= 0
                c={zv:1.0, bv:-H}; addrow(c,-np.inf,0.0)
        tvars[net][l]=tl
        prev_tlo=tlo_l; prev_thi=thi_l

# link z and t variables to previous layer t variables and x
for net in ('A','B'):
    W=nets[net]['W']; B=nets[net]['b']
    for l in range(3):
        Wl=W[l]; bl=B[l]
        for i in range(256):
            d=info[(net,l,i)]
            if d['kind']=='dead': continue
            if d['kind']=='lin':
                zv=d['z']
            else:
                zv=d['z']
            c={zv:-1.0}
            if l==0:
                for j in range(16):
                    if Wl[i,j]!=0: c[j]=c.get(j,0.0)+Wl[i,j]
            else:
                for j in range(256):
                    w=Wl[i,j]
                    if w==0: continue
                    tv=tvars[net][l-1][j]
                    if tv is None: continue
                    c[tv]=c.get(tv,0.0)+w
            addrow(c, bl[i]-1e-12, bl[i]+1e-12)

# crude interval bounds of outputs and of difference
for net in ('A','B'):
    ylo=nets[net]['b4']; yhi=nets[net]['b4']; W4=nets[net]['W4']
    for i in range(256):
        w=W4[i]
        if w==0: continue
        tlo,thi=tvars_y=( (0,0) if tvars[net][2][i] is None else None)
        d=info[(net,2,i)]
        if d['kind']=='dead': tl_,th_=0,0
        elif d['kind']=='lin': tl_,th_=d['lo'],d['hi']
        else: tl_,th_=0,d['hi']
        ylo+=min(w*tl_,w*th_); yhi+=max(w*tl_,w*th_)
    print(net,'output interval',[ylo,yhi])

# objective: maximize yA - yB
cobj=np.zeros(nvar)
const=nets['A']['b4']-nets['B']['b4']
for i in range(256):
    wA=nets['A']['W4'][i]; tvA=tvars['A'][2][i]
    if wA!=0 and tvA is not None: cobj[tvA]+=wA
    wB=nets['B']['W4'][i]; tvB=tvars['B'][2][i]
    if wB!=0 and tvB is not None: cobj[tvB]-=wB
print('nvar',nvar,'nrow',len(rows))

lbv=[];ubv=[]
integrality=np.zeros(nvar)
# bounds
def varbounds():
    lbv=[-1.0]*16+[0.0]*(nvar-16)
    ubv=[1.0]*16
    for (net,l,i),d in info.items():
        if d['kind']=='lin':
            lbv[d['z']]=d['lo']; ubv[d['z']]=d['hi']
        elif d['kind']=='relu':
            lbv[d['z']]=d['lo']; ubv[d['z']]=d['hi']
            lbv[d['t']]=0.0; ubv[d['t']]=d['hi']
            lbv[d['b']]=0.0; ubv[d['b']]=1.0
            integrality[d['b']]=1
    return lbv,ubv
lbv,ubv=varbounds()
A=sparse.csr_matrix((np.array([v for r in rows for v in r.values()]),
                     ), shape=(len(rows),nvar)) if False else None
# build sparse matrix properly
data=[];ri=[];ci=[]
for r,crow in enumerate(rows):
    for k,v in crow.items():
        data.append(v); ri.append(r); ci.append(k)
A=sparse.csr_matrix((data,(ri,ci)),shape=(len(rows),nvar))
cons=LinearConstraint(A,np.array(lb),np.array(ub))
res=milp(c=-cobj, constraints=cons, integrality=integrality,
         bounds=Bounds(np.array(lbv),np.array(ubv)),
         options={'time_limit':240,'mip_rel_gap':0.0})
print('status',res.status,res.message)
if res.x is not None:
    x=res.x[:16]
    print('x',np.round(x,6))
    val=const+float(cobj@res.x)
    print('MILP objective yA-yB =',val)
    np.save('/work/x_candidate.npy',x)
