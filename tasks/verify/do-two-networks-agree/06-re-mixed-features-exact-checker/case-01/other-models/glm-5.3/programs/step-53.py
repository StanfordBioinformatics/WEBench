# WHY: Build the exact per-unit big-M MILP for D=y_A-y_B over the full box with the tightened ReLU formulation (p <= U*z in addition to the standard rows), add cut dsign*D >= 1.02 so any incumbent is a witness, and solve with HiGHS (disp on) for sign +1 then sign -1.
import numpy as np, time
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy.sparse import coo_matrix

W = globals().get('W') if isinstance(globals().get('W'), dict) else {k:v for k,v in globals().items() if k.startswith(('A_','B_'))}
net = {N: dict(W1=np.asarray(W[N+'_W1']),b1=np.asarray(W[N+'_b1']),
               W2=np.asarray(W[N+'_W2']),b2=np.asarray(W[N+'_b2']),
               W3=np.asarray(W[N+'_W3']),b3=np.asarray(W[N+'_b3']),
               W4=np.asarray(W[N+'_W4']),b4=np.asarray(W[N+'_b4'])) for N in ['A','B']}
BOX=1.0; CUT=1.02

def build():
    LB=[];UB=[];INT=[]
    def newv(lo,hi,integ=0):
        LB.append(float(lo));UB.append(float(hi));INT.append(integ);return len(LB)-1
    rowsI=[];rowsJ=[];rowsV=[];RL=[];RU=[]
    def addrow(items,lo,hi):
        r=len(RL)
        for (j,v) in items:
            rowsI.append(r);rowsJ.append(j);rowsV.append(v)
        RL.append(lo);RU.append(hi)
    xv=[newv(-BOX,BOX) for _ in range(16)]
    h3v={}
    for N in ['A','B']:
        n=net[N]
        W1=n['W1']; b1=n['b1']; W2=n['W2']; b2=n['b2']; W3=n['W3']; b3=n['b3']; W4=n['W4']
        use1=np.abs(W2).sum(axis=0)>0
        use2=np.abs(W3).sum(axis=0)>0
        use3=np.abs(W4[0])>0
        s1=np.abs(W1).sum(axis=1)
        lo1=b1-BOX*s1; up1=b1+BOX*s1
        h1v=[None]*256; kind1=['dead']*256
        h1lo=np.zeros(256); h1hi=np.zeros(256)
        for j in range(256):
            if (not use1[j]) or up1[j]<=0: continue
            if lo1[j]>=0:
                v=newv(lo1[j],up1[j]); h1v[j]=v; kind1[j]='act'
                h1lo[j]=lo1[j]; h1hi[j]=up1[j]
                items=[(v,1.0)]
                for i in range(16):
                    if W1[j,i]!=0: items.append((xv[i],-W1[j,i]))
                addrow(items,b1[j],b1[j])
            else:
                p=newv(lo1[j],up1[j]); h=newv(0.0,max(up1[j],0.0)); z=newv(0,1,1)
                h1v[j]=h; kind1[j]='amb'
                h1hi[j]=max(up1[j],0.0)
                items=[(p,1.0)]
                for i in range(16):
                    if W1[j,i]!=0: items.append((xv[i],-W1[j,i]))
                addrow(items,b1[j],b1[j])
                M=-lo1[j]; U=max(up1[j],0.0)
                addrow([(h,1.0),(p,-1.0)],0.0,np.inf)
                addrow([(h,1.0),(p,-1.0),(z,M)],-np.inf,M)
                addrow([(h,1.0),(z,-U)],-np.inf,0.0)
                addrow([(p,1.0),(z,-U)],-np.inf,0.0)   # tightening p <= U z
        W2p=np.clip(W2,0,None); W2m=np.clip(W2,None,0)
        lo2=b2+W2p@h1lo+W2m@h1hi; up2=b2+W2p@h1hi+W2m@h1lo
        h2v=[None]*256; kind2=['dead']*256
        h2lo=np.zeros(256); h2hi=np.zeros(256)
        for j in range(256):
            if (not use2[j]) or up2[j]<=0: continue
            items=[(None,1.0)]
            def p2items(pv):
                it=[(pv,1.0)]
                for k in range(256):
                    if kind1[k]!='dead' and W2[j,k]!=0: it.append((h1v[k],-W2[j,k]))
                return it
            if lo2[j]>=0:
                v=newv(lo2[j],up2[j]); h2v[j]=v; kind2[j]='act'
                h2lo[j]=lo2[j]; h2hi[j]=up2[j]
                addrow(p2items(v),b2[j],b2[j])
            else:
                p=newv(lo2[j],up2[j]); h=newv(0.0,max(up2[j],0.0)); z=newv(0,1,1)
                h2v[j]=h; kind2[j]='amb'
                h2hi[j]=max(up2[j],0.0)
                addrow(p2items(p),b2[j],b2[j])
                M=-lo2[j]; U=max(up2[j],0.0)
                addrow([(h,1.0),(p,-1.0)],0.0,np.inf)
                addrow([(h,1.0),(p,-1.0),(z,M)],-np.inf,M)
                addrow([(h,1.0),(z,-U)],-np.inf,0.0)
                addrow([(p,1.0),(z,-U)],-np.inf,0.0)
        W3p=np.clip(W3,0,None); W3m=np.clip(W3,None,0)
        lo3=b3+W3p@h2lo+W3m@h2hi; up3=b3+W3p@h2hi+W3m@h2lo
        h3v[N]=[None]*256
        for j in range(256):
            if (not use3[j]) or up3[j]<=0: continue
            def p3items(pv):
                it=[(pv,1.0)]
                for k in range(256):
                    if kind2[k]!='dead' and W3[j,k]!=0: it.append((h2v[k],-W3[j,k]))
                return it
            if lo3[j]>=0:
                v=newv(lo3[j],up3[j]); h3v[N][j]=v
                addrow(p3items(v),b3[j],b3[j])
            else:
                p=newv(lo3[j],up3[j]); h=newv(0.0,max(up3[j],0.0)); z=newv(0,1,1)
                h3v[N][j]=h
                addrow(p3items(p),b3[j],b3[j])
                M=-lo3[j]; U=max(up3[j],0.0)
                addrow([(h,1.0),(p,-1.0)],0.0,np.inf)
                addrow([(h,1.0),(p,-1.0),(z,M)],-np.inf,M)
                addrow([(h,1.0),(z,-U)],-np.inf,0.0)
                addrow([(p,1.0),(z,-U)],-np.inf,0.0)
    b4A=float(net['A']['b4'][0]); b4B=float(net['B']['b4'][0])
    ditems=[]
    for j in range(256):
        if h3v['A'][j] is not None and net['A']['W4'][0,j]!=0: ditems.append((h3v['A'][j], float(net['A']['W4'][0,j])))
        if h3v['B'][j] is not None and net['B']['W4'][0,j]!=0: ditems.append((h3v['B'][j], -float(net['B']['W4'][0,j])))
    return A_mat(LB,UB,INT,rowsI,rowsJ,rowsV,RL,RU,xv,ditems,b4A,b4B)

def A_mat(LB,UB,INT,rowsI,rowsJ,rowsV,RL,RU,xv,ditems,b4A,b4B):
    A=coo_matrix((rowsV,(rowsI,rowsJ)),shape=(len(RL),len(LB))).tocsr()
    return A,LB,UB,INT,RL,RU,xv,ditems,b4A,b4B

A,LB,UB,INT,RL,RU,xv,ditems,b4A,b4B=build()
print('model:',len(LB),'vars',int(sum(INT)),'binaries',len(RL),'rows')

def solve(dsign,tl):
    rhs = CUT - dsign*(b4A-b4B)
    A2=A.tolil()
    extra=np.zeros((1,len(LB)))
    for (j,v) in ditems: extra[0,j]+= dsign*v
    from scipy.sparse import vstack
    Afull=vstack([A, coo_matrix(extra)]).tocsr()
    RL2=list(RL)+[rhs]; RU2=list(RU)+[np.inf]
    c=np.zeros(len(LB))
    for (j,v) in ditems: c[j]+=-dsign*v
    t0=time.time()
    res=milp(c, constraints=LinearConstraint(Afull,np.array(RL2),np.array(RU2)),
             integrality=np.array(INT), bounds=Bounds(np.array(LB),np.array(UB)),
             options={'time_limit':tl,'mip_rel_gap':0.3,'presolve':True,'disp':True})
    print(f"dsign={dsign} status={res.status} {res.message[:100]} time={time.time()-t0:.0f}s")
    if res.x is not None:
        rowval=(-res.fun)/dsign
        D=rowval+(b4A-b4B)
        print('INCUMBENT D =',D)
        x=res.x[xv]
        print('x=',np.round(x,6))
        np.save(f'/work/wit_{int(dsign)}.npy',x)
        return x,D
    print('no incumbent; dual bound:',getattr(res,'mip_dual_bound',None))
    return None,None

x1,D1=solve(1.0,380)
if D1 is None or abs(D1)<1.0:
    x2,D2=solve(-1.0,380)
