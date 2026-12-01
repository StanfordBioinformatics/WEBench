# WHY: Debug (allowed): clean toy + net-A-only big-M model, fixed variable bookkeeping, to
# isolate the infeasibility. If net A alone at x=0 is infeasible the bug is in the encoding of
# dead/lin/relu units; if feasible, the earlier failure came from combining A and B with a
# shared x block.
import numpy as np
from scipy.optimize import linprog
from scipy import sparse

def build(Ws,bs,xfix=None):
    L=len(Ws); n_in=Ws[0].shape[1]
    nvar=n_in; au=[]; aub=[]; eq=[]; eqb=[]
    bvars={}
    def row(c,lo,hi):
        if lo==hi: eq.append(c); eqb.append(lo)
        else:
            if hi!=np.inf: au.append(dict(c)); aub.append(hi)
            if lo!=-np.inf: au.append({k:-v for k,v in c.items()}); aub.append(-lo)
    tv_all=[]; zinfo={}
    prev_lo=prev_hi=None
    for l in range(L):
        Wl=Ws[l]; bl=bs[l]; n=len(bl)
        if l==0:
            s=np.abs(Wl).sum(axis=1); lo=bl-s; hi=bl+s
        else:
            lo=bl+np.where(Wl>0,Wl*prev_lo,Wl*prev_hi).sum(axis=1)
            hi=bl+np.where(Wl>0,Wl*prev_hi,Wl*prev_lo).sum(axis=1)
        tvl=[]; tlo=np.zeros(n); thi=np.zeros(n)
        for i in range(n):
            if hi[i]<=0:
                tvl.append(None); zinfo[(l,i)]=('dead',None,None)
            elif lo[i]>=0:
                v=nvar; nvar+=1; tvl.append(v); tlo[i]=lo[i]; thi[i]=hi[i]
                zinfo[(l,i)]=('lin',v,lo[i],hi[i],v)
            else:
                zv=nvar; nvar+=1; tv=nvar; nvar+=1; bv=nvar; nvar+=1
                tvl.append(tv); thi[i]=hi[i]
                M0=-lo[i]; H=hi[i]
                zinfo[(l,i)]=('relu',zv,lo[i],hi[i],tv,bv)
                row({tv:1.0,zv:-1.0},0.0,np.inf)
                row({tv:1.0,zv:-1.0},-np.inf,M0)            # placeholder row (always true)
                row({tv:1.0,zv:-1.0,bv:-M0},-np.inf,0.0)    # t-z-M0 b <= 0
                row({tv:1.0,bv:-H},-np.inf,0.0)
                row({zv:1.0,bv:-H},-np.inf,0.0)
        tv_all.append(tvl); prev_lo=tlo; prev_hi=thi
    for l in range(L):
        Wl=Ws[l]; bl=bs[l]; n=len(bl)
        for i in range(n):
            k=zinfo[(l,i)]
            if k[0]=='dead': continue
            zv=k[1]; c={zv:-1.0}
            if l==0:
                for j in range(n_in):
                    if Wl[i,j]!=0: c[j]=c.get(j,0.0)+Wl[i,j]
            else:
                for j in range(n):
                    w=Wl[i,j]
                    if w==0: continue
                    t=tv_all[l-1][j]
                    if t is None: continue
                    c[t]=c.get(t,0.0)+w
            row(c,bl[i],bl[i])
    lbv=np.full(nvar,-np.inf); ubv=np.full(nvar,np.inf)
    lbv[:n_in]=-1.0; ubv[:n_in]=1.0
    if xfix is not None: lbv[:n_in]=xfix; ubv[:n_in]=xfix
    for (l,i),k in zinfo.items():
        if k[0]=='lin':
            lbv[k[1]]=k[2]; ubv[k[1]]=k[3]
        elif k[0]=='relu':
            lbv[k[1]]=k[2]; ubv[k[1]]=k[3]
            lbv[k[4]]=0.0; ubv[k[4]]=k[3]
            lbv[k[5]]=0.0; ubv[k[5]]=1.0
    return nvar,au,aub,eq,eqb,lbv,ubv,zinfo,tv_all

def tomat(rows_,n):
    data=[];ri=[];ci=[]
    for r,crow in enumerate(rows_):
        for k,v in crow.items(): data.append(v); ri.append(r); ci.append(k)
    return sparse.csr_matrix((data,(ri,ci)),shape=(len(rows_),n))

rng=np.random.default_rng(0)
W1=rng.normal(size=(4,3)); b1=rng.normal(size=4)
W2=rng.normal(size=(2,4)); b2=rng.normal(size=2)
nvar,au,aub,eq,eqb,lbv,ubv,zi,tva=build([W1,W2],[b1,b2],0.0)
Aub=tomat(au,nvar); Aeq=tomat(eq,nvar)
res=linprog(np.zeros(nvar),A_ub=Aub.tocsc(),b_ub=np.array(aub),A_eq=Aeq.tocsc(),b_eq=np.array(eqb),
            bounds=list(zip(lbv,ubv)),method='highs')
print('toy status',res.status,res.message)

z=np.load('/work/_public.npz')
WA=[np.array(z[f'A_W{l}'],float) for l in (1,2,3)]
bA=[np.array(z[f'A_b{l}'],float) for l in (1,2,3)]
nvar,au,aub,eq,eqb,lbv,ubv,zi,tva=build(WA,bA,0.0)
Aub=tomat(au,nvar); Aeq=tomat(eq,nvar)
print('A net nvar',nvar,'ub',Aub.shape[0],'eq',Aeq.shape[0])
res=linprog(np.zeros(nvar),A_ub=Aub.tocsc(),b_ub=np.array(aub),A_eq=Aeq.tocsc(),b_eq=np.array(eqb),
            bounds=list(zip(lbv,ubv)),method='highs')
print('A at x=0 status',res.status,res.message)
