# WHY: Constrain border operator errors while refining the same weight-only two-layer objective.
import numpy as np
from scipy.linalg import solve
from scipy.optimize import brentq, minimize
z=np.load("/work/source_arrays.npz")
m=np.load("/work/joint_metric.npz")
p=np.load("/work/position_metrics.npz")
G1,H1,Q1=m["G1"],m["H1"],m["Q1"]
RAA,RAQ,RQQ=m["RAA"],m["RAQ"],m["RQQ"]
M,rgb,ss,reg=m["M"],m["rgb"],m["ss"],m["reg"]
bar,mu,cb=m["bar"],m["mu"],m["centerbias"]
vg=m["validgram"]
w=z["conv1_w"].reshape(32,3,15)
w2=z["conv2_w"].reshape(64,32,15)
c=np.load("/work/analytic_first.npz")
u0=c["conv1_w"].reshape(32,3,15)
def inn(a,K,b):
    return np.einsum("jct,cd,ts,jds->j",a,rgb,K,b,optimize=True)
groups=[(np.array([0]),np.arange(32)),(np.array([31]),np.arange(32)),
        (np.arange(32),np.array([0])),(np.arange(32),np.array([31]))]
groups += [(np.array([y]),np.array([x])) for y in [0,31] for x in [0,31]]
EG,EH,EQ=[],[],[]
for ys,xs in groups:
    ix=np.ix_(ys,xs)
    g=p["G"][ix].mean((0,1));h=p["H"][ix].mean((0,1));q=p["Q"][ix].mean((0,1))
    den=inn(w,q,w).sum()
    EG.append(g/den);EH.append(h/den);EQ.append(q/den)
EG,EH,EQ=map(np.asarray,(EG,EH,EQ))
def edge_errors(u):
    return np.array([(inn(u,g,u)-2*inn(u,h,w)+inn(w,q,w)).sum()
                     for g,h,q in zip(EG,EH,EQ)])
initial_edges=edge_errors(u0)
caps=1.05**2*initial_edges+1e-10
L=np.linalg.cholesky(G1);Li=np.linalg.inv(L)
def grams(u):
    gg=np.einsum("jct,cd,jds,mnts->jmn",u,rgb,u,RAA,optimize=True)
    hh=np.einsum("jct,cd,jds,mnts->jmn",u,rgb,w,RAQ,optimize=True)
    qq=np.einsum("jct,cd,jds,mnts->jmn",w,rgb,w,RQQ,optimize=True)
    bias=cb[:,None,None]**2*vg
    return gg+bias,hh+bias,qq+bias
def second(u):
    g,h,q=grams(u);v=np.zeros_like(w2)
    for j in range(32):
        gg=(g[j]*M[j]+g[j].T*M[j].T)/2
        raw=w2[:,j]@solve(gg,h[j]*M[j],assume_a="pos").T
        a=solve(gg,np.ones(15),assume_a="pos")
        raw+=(w2[:,j].sum(1)-raw.sum(1))[:,None]*a/a.sum()
        v[:,j]=raw
    return v
def first(v,dual0):
    A=np.empty((32,15,15));H=A.copy()
    for j in range(32):
        A[j]=np.einsum("mn,mnts->ts",(v[:,j].T@v[:,j])*M[j],RAA)+reg[j]*G1
        H[j]=np.einsum("mn,mnts->ts",(v[:,j].T@w2[:,j])*M[j],RAQ)+reg[j]*H1
    def evaluate(lam,ret=False):
        ae=np.einsum("r,rts->ts",lam,EG)
        he=np.einsum("r,rts->ts",lam,EH)
        u=np.zeros_like(w)
        for j in range(32):
            a=Li@(A[j]+ae)@Li.T
            ev,E=np.linalg.eigh((a+a.T)/2)
            rhs=(w[j]@(H[j]+he).T@Li.T)@E
            en=np.einsum("ct,cd,dt->t",rhs,rgb,rhs)
            def f(t):return np.sum(en/(ev+t)**2)-ss[j]
            lo=-ev[0]+max(1e-13,abs(ev[0])*1e-11)
            hi=max(1.,ev[-1],np.sqrt(en.sum()/ss[j]))
            while f(hi)>0:hi=2*hi+1
            t=brentq(f,lo,hi,xtol=1e-13)
            u[j]=((rhs/(ev+t))@E.T)@Li
        errors=edge_errors(u)
        value=(np.einsum("jct,cd,jts,jds->",u,rgb,A,u)
               -2*np.einsum("jct,cd,jts,jds->",u,rgb,H,w)
               +lam@(errors-caps))
        if ret:return u,errors
        return -value,caps-errors
    opt=minimize(evaluate,dual0,jac=True,method="L-BFGS-B",
                 bounds=[(0,None)]*len(caps),
                 options={"maxiter":180,"ftol":1e-13,"gtol":1e-8})
    u,errors=evaluate(opt.x,ret=True)
    return u,opt.x,opt.success,np.max(errors/caps)
def stats(u,v):
    g,h,q=grams(u)
    ef=inn(u,G1,u)-2*inn(u,H1,w)+ss
    d=np.einsum("ojm,jmn,ojn->o",w2,q*M,w2)
    vv=np.einsum("ojm,jmn,ojn->o",v,g*M,v)
    vh=np.einsum("ojm,jmn,ojn->o",v,h*M,w2)
    er=(vv-2*vh+d).sum()
    return er+reg@ef,np.sqrt(ef.sum()/ss.sum()),np.sqrt(er/d.sum()),np.sqrt(vv/d)
u=u0.copy();v=second(u);dual=np.zeros(len(caps))
for it in range(1,9):
    u,dual,ok,violation=first(v,dual)
    v=second(u)
    if it in [1,2,4,8]:
        obj,ef,e2,ratios=stats(u,v)
        print("iteration",it,"objective",obj,"first/path errors",ef,e2,
              "max cap ratio",violation,"dual optimizer success",ok)
print("Edge errors initial/final (relative RMS):",np.sqrt(np.column_stack((initial_edges,edge_errors(u)))))
print("conv2 path-norm ratios min/median/max:",ratios.min(),np.median(ratios),ratios.max())
print("Relative weight changes:",np.linalg.norm(u-u0)/np.linalg.norm(u0),np.linalg.norm(v-w2)/np.linalg.norm(w2))
out={k:z[k].copy() for k in z.files if k!="cam_blur"}
out["conv1_w"]=u.reshape(32,3,3,5)
out["conv1_b"]=z["conv1_b"]+np.einsum("jct,t,c->j",w-u,bar,mu)
out["conv2_w"]=v.reshape(64,32,5,3)
np.savez("/work/analytic_guarded.npz",**out)
np.savez("/work/guard_metrics.npz",EG=EG,EH=EH,EQ=EQ,caps=caps,dual=dual,path_norm_ratios=ratios)
