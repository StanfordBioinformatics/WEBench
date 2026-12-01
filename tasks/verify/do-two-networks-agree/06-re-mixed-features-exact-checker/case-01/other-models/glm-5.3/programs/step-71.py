# WHY: LP diving on the exact certificate-parameterized model: maximize D with the LP, fix binaries near 0/1 to their rounded value, re-solve; once all binaries are fixed, g=relu(e) holds exactly, so the LP objective equals the true y_A-y_B at the solution x. This yields a witness with |D|>1 if the dive succeeds. (Allowed: LP/MILP analysis over the input domain with the witness it returns.)
import numpy as np, time
from math import gcd
from fractions import Fraction as F
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

t00=time.time()
W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}
def sig(vec):
    d=1
    for f in vec: d=d*f.denominator//gcd(d,f.denominator)
    ints=[int(f*d) for f in vec]
    g=0
    for v in ints: g=gcd(g,abs(v))
    if g==0: return tuple([0]*len(vec))
    return tuple(v//g for v in ints)
def split2(f):
    n=f.numerator; dd=f.denominator; p=0
    while n%2==0: n//=2; p+=1
    while dd%2==0: dd//=2; p-=1
    return F(n,dd),p
xkeys=[('x',i) for i in range(16)]
def unit_bounds(d,c,varkeys,ubounds):
    ub=c; lb=c
    for k in varkeys:
        coef=d.get(k,F(0))
        if k[0]=='x': lo,hi=F(-1),F(1)
        else: lo,hi=F(0),ubounds[k]
        if coef>0: ub+=coef*hi; lb+=coef*lo
        else: ub+=coef*lo; lb+=coef*hi
    return lb,ub
def classify(exprs,varkeys,ubounds):
    kinds={};gassign={};scales={};gdefs={};rest=[]
    for u in exprs:
        d,c=exprs[u]
        lb,ub=unit_bounds(d,c,varkeys,ubounds)
        if ub<=0: kinds[u]=0
        elif lb>=0: kinds[u]=1
        else: rest.append(u)
    sigs={}
    for u in rest:
        d,c=exprs[u]
        vec=[d.get(k,F(0)) for k in varkeys]+[c]
        sigs.setdefault(sig(vec),[]).append(u)
    gcount=0
    for s,members in sigs.items():
        first=next(i for i,v in enumerate(s) if v!=0)
        cs={}
        for u in members:
            d,c=exprs[u]
            vec=[d.get(k,F(0)) for k in varkeys]+[c]
            cs[u]=vec[first]/F(s[first])
        ps={};B=1
        for u in members:
            a,p=split2(cs[u]); ps[u]=(a,p)
            B=B*a.denominator//gcd(B,a.denominator)
        oddints={u:ps[u][0].numerator*(B//ps[u][0].denominator) for u in members}
        g=0
        for v in oddints.values(): g=gcd(g,v)
        oddints={u:v//g for u,v in oddints.items()}
        pmin=min(p for _,p in ps.values()); pmax=max(p for _,p in ps.values())
        t=-(pmin+pmax)//2
        t=min(t,29-pmax); t=max(t,-30-pmin)
        grp=gcount;gcount+=1
        u0=members[0]
        s0=F(B//g)*F(2)**t
        gdefs[grp]=[F(v)*cs[u0]/s0 for v in s]
        for u in members:
            kinds[u]=2;gassign[u]=grp
            a,p=ps[u]
            scales[u]=F(oddints[u])*F(2)**(p+t)
    return kinds,gassign,scales,gdefs,gcount
exprs1={}
for N in ['A','B']:
    W1=net[N]['W1']; b1=net[N]['b1']
    for i in range(256):
        d={('x',j):F(float(W1[i,j])) for j in range(16) if W1[i,j]!=0}
        exprs1[(N,i)]=(d,F(float(b1[i])))
kinds1,gassign1,scales1,gdefs1,ng1=classify(exprs1,xkeys,None)
def e_bounds(vec,varkeys,ubf):
    lb=float(vec[-1]); ub=float(vec[-1])
    for i,k in enumerate(varkeys):
        c=vec[i]
        if k[0]=='x': lo,hi=-1.0,1.0
        else: lo,hi=0.0,ubf[k]
        if c>0: ub+=float(c)*hi; lb+=float(c)*lo
        else: ub+=float(c)*lo; lb+=float(c)*hi
    return lb,ub
ub1f={}
for g in range(ng1):
    lb,ub=e_bounds(gdefs1[g],xkeys,None); ub1f[('g',1,g)]=max(0.0,ub)
varkeys2=xkeys+[('g',1,g) for g in range(ng1)]
ubounds2={('x',i):F(1) for i in range(16)}
for g in range(ng1): ubounds2[('g',1,g)]=F(ub1f[('g',1,g)])
def build_layer(N,l,pk,pga,psc,prev_exprs,varkeys):
    Wm=net[N][f'W{l}']; bm=net[N][f'b{l}']
    exprs={}
    for i in range(Wm.shape[0]):
        acc={};const=F(float(bm[i]))
        for j in range(Wm.shape[1]):
            w=F(float(Wm[i,j]))
            if w==0: continue
            kd=pk[(N,j)]
            if kd==0: continue
            if kd==1:
                d,c=prev_exprs[(N,j)]
                for k,co in d.items(): acc[k]=acc.get(k,F(0))+w*co
                const+=w*c
            else:
                key=('g',l-1,pga[(N,j)])
                acc[key]=acc.get(key,F(0))+w*psc[(N,j)]
        exprs[(N,i)]=(acc,const)
    return exprs
exprs2=build_layer('A',2,kinds1,gassign1,scales1,exprs1,varkeys2)
exprs2.update(build_layer('B',2,kinds1,gassign1,scales1,exprs1,varkeys2))
kinds2,gassign2,scales2,gdefs2,ng2=classify(exprs2,varkeys2,ubounds2)
ub2f={}
for g in range(ng2):
    lb,ub=e_bounds(gdefs2[g],varkeys2,ub1f); ub2f[('g',2,g)]=max(0.0,ub)
varkeys3=xkeys+[('g',1,g) for g in range(ng1)]+[('g',2,g) for g in range(ng2)]
ubounds3=dict(ubounds2)
for g in range(ng2): ubounds3[('g',2,g)]=F(ub2f[('g',2,g)])
ubf_all=dict(ub1f); ubf_all.update(ub2f)
exprs3=build_layer('A',3,kinds2,gassign2,scales2,exprs2,varkeys3)
exprs3.update(build_layer('B',3,kinds2,gassign2,scales2,exprs2,varkeys3))
kinds3,gassign3,scales3,gdefs3,ng3=classify(exprs3,varkeys3,ubounds3)
def out_expr(N):
    W4=net[N]['W4']; b4=net[N]['b4']
    acc={};const=F(float(b4[0]))
    for j in range(256):
        w=F(float(W4[0,j]))
        if w==0: continue
        kd=kinds3[(N,j)]
        if kd==0: continue
        if kd==1:
            d,c=exprs3[(N,j)]
            for k,co in d.items(): acc[k]=acc.get(k,F(0))+w*co
            const+=w*c
        else:
            key=('g',3,gassign3[(N,j)])
            acc[key]=acc.get(key,F(0))+w*scales3[(N,j)]
    return acc,const
yA=out_expr('A'); yB=out_expr('B')
assert yA[1]==yB[1]
obj={}
for k in set(yA[0])|set(yB[0]):
    a=yA[0].get(k,F(0)); b=yB[0].get(k,F(0))
    if a!=b: obj[k]=float(a-b)
need={1:set(),2:set(),3:set()}
for k in obj: need[k[1]].add(k[2])
for g in list(need[3]):
    for kk,co in zip(varkeys3,gdefs3[g]):
        if co!=0 and kk[0]=='g': need[kk[1]].add(kk[2])
for g in list(need[2]):
    for kk,co in zip(varkeys2,gdefs2[g]):
        if co!=0 and kk[0]=='g' and kk[1]==1: need[1].add(kk[2])
nv=0;VL=[];VU=[];VI=[]
def newv(lo,hi,integ=0):
    global nv
    VL.append(lo);VU.append(hi);VI.append(integ);nv+=1
    return nv-1
xv=[newv(-1.0,1.0) for _ in range(16)]
vidx={}
for l in (1,2,3):
    for g in need[l]:
        gd = gdefs1 if l==1 else (gdefs2 if l==2 else gdefs3)
        vk = xkeys if l==1 else (varkeys2 if l==2 else varkeys3)
        ubf = None if l==1 else ubf_all
        lb,ub=e_bounds(gd[g],vk,ubf)
        U=max(ub,0.0)
        vidx[('e',l,g)]=newv(lb,U)
        vidx[('g',l,g)]=newv(0.0,U)
        vidx[('z',l,g)]=newv(0,1,1)
rowsI=[];rowsJ=[];rowsV=[];RL=[];RU=[]
def addrow(items,lo,hi):
    r=len(RL)
    for (j,v) in items:
        if v!=0: rowsI.append(r);rowsJ.append(j);rowsV.append(v)
    RL.append(lo);RU.append(hi)
def keyvar(kk):
    if kk[0]=='x': return xv[kk[1]]
    return vidx[('g',kk[1],kk[2])]
for l,vk in ((1,xkeys),(2,varkeys2),(3,varkeys3)):
    gd = gdefs1 if l==1 else (gdefs2 if l==2 else gdefs3)
    for g in need[l]:
        vec=gd[g]
        items=[(vidx[('e',l,g)],1.0)]
        const=float(vec[-1])
        for i,kk in enumerate(vk):
            c=vec[i]
            if c!=0: items.append((keyvar(kk),-float(c)))
        addrow(items,const,const)
        # bounds of e for this group
        ubf = None if l==1 else ubf_all
        lb,ub=e_bounds(vec,vk,ubf)
        L=lb; U=max(ub,0.0)
        z=vidx[('z',l,g)]; e=vidx[('e',l,g)]; gv=vidx[('g',l,g)]
        addrow([(e,1.0),(z,-U)],-np.inf,0.0)
        addrow([(e,1.0),(z,L)],L,np.inf)
        addrow([(gv,1.0),(e,-1.0)],0.0,np.inf)
        addrow([(gv,1.0),(z,-U)],-np.inf,0.0)
        addrow([(gv,1.0),(e,-1.0),(z,-L)],-np.inf,-L)
A=coo_matrix((rowsV,(rowsI,rowsJ)),shape=(len(RL),nv)).tocsr()
cvec=np.zeros(nv)
for k,c in obj.items(): cvec[vidx[('g',k[1],k[2])]]+=c
zvars=[vidx[('z',l,g)] for l in (1,2,3) for g in need[l]]
RLa=np.array(RL); RUa=np.array(RU)
VL0=np.array(VL); VU0=np.array(VU)
print('model:',nv,'vars,',len(zvars),'binaries,',len(RL),'rows; build',time.time()-t00)

def solve_lp(fixed, sign):
    lo=VL0.copy(); hi=VU0.copy()
    for j,v in fixed.items():
        lo[j]=v; hi[j]=v
    res=milp(-sign*cvec, constraints=LinearConstraint(A,RLa,RUa),
             integrality=np.zeros(nv), bounds=Bounds(lo,hi),
             options={'time_limit':60,'presolve':True})
    return res

def dive(sign, budget):
    fixed={}
    history=[]
    t0=time.time()
    round_no=0
    while True:
        if time.time()-t0>budget:
            print(f'  dive sign={sign}: budget exceeded'); return None
        res=solve_lp(fixed,sign)
        round_no+=1
        if res.x is None:
            print(f'  round {round_no}: LP infeasible (fixed={len(fixed)})')
            # backtrack: undo last batch, fix single most extreme instead
            if not history:
                return None
            kind,payload=history.pop()
            if kind=='batch':
                for j in payload: fixed.pop(j)
                # fix single most extreme from that batch using last known values
                if 'lastvals' in globals() and False: pass
                # re-solve to get values, then fix single
                res2=solve_lp(fixed,sign)
                if res2.x is None:
                    continue
                vals={j:res2.x[j] for j in payload}
                j0=min(payload,key=lambda j:min(vals[j],1-vals[j]))
                v0=1 if vals[j0]>0.5 else 0
                fixed[j0]=v0
                history.append(('single',[j0]))
            else:
                # single fix failed; flip it
                j0=payload[0]
                fixed[j0]=1-fixed[j0]
                history.append(('single',[j0]))
            continue
        sol=res.x
        Dv=sign*float(cvec.dot(sol))
        cand_lo=[j for j in zvars if j not in fixed and sol[j]<=0.1]
        cand_hi=[j for j in zvars if j not in fixed and sol[j]>=0.9]
        nfrac=len(zvars)-len(fixed)-len(cand_lo)-len(cand_hi)
        print(f'  round {round_no}: D={Dv:.4f} fixed={len(fixed)} near0={len(cand_lo)} near1={len(cand_hi)} frac={nfrac} t={time.time()-t0:.0f}s')
        if len(fixed)==len(zvars):
            print(f'  DIVE COMPLETE: D={Dv:.6f}')
            return sol,Dv
        if cand_lo or cand_hi:
            batch=[]
            for j in cand_lo: fixed[j]=0; batch.append(j)
            for j in cand_hi: fixed[j]=1; batch.append(j)
            history.append(('batch',batch))
        else:
            free=[j for j in zvars if j not in fixed]
            j0=min(free,key=lambda j:min(sol[j],1-sol[j]))
            v0=1 if sol[j0]>0.5 else 0
            fixed[j0]=v0
            history.append(('single',[j0]))

print('=== dive sign=+1 (maximize D) ===')
r=dive(1.0, 420)
if r is None:
    print('=== dive sign=-1 (maximize -D) ===')
    r=dive(-1.0, 420)
if r is not None:
    sol,Dv=r
    x=sol[xv]
    print('witness D=',Dv)
    print('x=',np.round(x,6))
    np.save('/work/witness.npy', x)
