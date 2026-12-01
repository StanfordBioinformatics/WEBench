# WHY: Optimize only an algebraic linear-subsystem reduction objective; no networks, examples, activations, or EXECUTE results are used.
import numpy as np, json
from scipy.linalg import solve_discrete_lyapunov, cholesky, solve_triangular
from scipy.optimize import minimize
J=np.load('/work/joint.npz'); R=np.load('/work/reductions.npz'); L=np.load('/work/linear_analysis.npz')
sel=json.load(open('/work/selection.json'))['best'][1]
m,n,b=J['m'],J['n'],J['b']
tr,tl=R[sel+'_tr'],R[sel+'_tl']
weights=[]
for p in ['A','B']:
    k=len(L[p+'_core'])
    weights.extend([.5]*k+[.5]*k+[1.]*k+[3.]*4)
weights=np.array(weights)
C=weights[:,None]*J['c']
rho=.99; sq=np.sqrt(1-rho*rho)
cov=np.zeros((48,9,9)); cov[:,:,:][:,:8,:8]=J['cov'][:48]
cov[0,8,8]=1.
def pack(a,nn,bb):return np.r_[a.ravel(),nn.ravel(),bb]
def unpack(x):return x[:196].reshape(14,14),x[196:308].reshape(14,8),x[308:]
def matrices(x):
    a,nn,bb=unpack(x)
    A=np.zeros((31,31)); B=np.zeros((31,9))
    A[:16,:16]=m; A[16:30,16:30]=a
    A[:16,30]=rho*b; A[16:30,30]=rho*bb; A[30,30]=rho
    B[:16,:8]=n; B[16:30,:8]=nn
    B[:16,8]=sq*b; B[16:30,8]=sq*bb; B[30,8]=sq
    return A,B
def calc(x,grad=True):
    a,nn,bb=unpack(x)
    radius=max(abs(np.linalg.eigvals(a)))
    if radius>=.9998:
        return (1e4+np.sum(x*x),2*x) if grad else (np.inf,None,None)
    A,B=matrices(x)
    powers=[np.eye(31)]; XX=[B@rr@B.T for rr in cov]
    S=XX[0].copy()
    for k in range(1,48):
        powers.append(powers[-1]@A)
        v=powers[k]@XX[k]; S+=v+v.T
    P=solve_discrete_lyapunov(A,S); P=(P+P.T)/2
    cr=np.linalg.solve(P[16:30,16:30],(C@P[:16,16:30]).T).T
    ce=np.c_[C,-cr,np.zeros((len(C),1))]
    loss=np.sum((ce@P)*ce)
    if not grad:return loss,cr/weights[:,None],P
    Q=solve_discrete_lyapunov(A.T,ce.T@ce); Q=(Q+Q.T)/2
    ga=2*Q@A@P
    gb=2*Q@B@cov[0]
    gp=np.zeros((31,31))
    for k in range(47,0,-1):
        gp+=2*Q@XX[k]
        ga+=powers[k-1].T@gp
        gp=gp@A.T
        gb+=2*(powers[k].T@Q+Q@powers[k])@B@cov[k]
    g=pack(ga[16:30,16:30],gb[16:30,:8],rho*ga[16:30,30]+sq*gb[16:30,8])
    return loss,g
x0=pack(tl@m@tr,tl@n,tl@b)
f0,cr,p0=calc(x0,False)
chol=cholesky(p0[16:30,16:30],lower=True)
a,nn,bb=unpack(x0)
x0=pack(np.linalg.solve(chol,a@chol),np.linalg.solve(chol,nn),np.linalg.solve(chol,bb))
f0,g0=calc(x0)
print('Initial algebraic objective with optimal weight-derived readout',f0,'gradient norm',np.linalg.norm(g0))
rng=np.random.default_rng(101)
for idx in rng.choice(len(x0),6,replace=False):
    step=1e-6; xp=x0.copy(); xm=x0.copy(); xp[idx]+=step; xm[idx]-=step
    fd=(calc(xp,False)[0]-calc(xm,False)[0])/(2*step)
    print('derivative check',idx,'analytic',g0[idx],'finite difference',fd)
cnt=[0]; best=[f0,x0.copy()]
def fun(x):
    f,g=calc(x)
    if f<best[0]:best[:]=[f,x.copy()]
    return f,g
def cb(x):
    cnt[0]+=1
    if cnt[0]%25==0:
        print('iteration',cnt[0],'best weight objective',best[0],flush=True)
res=minimize(fun,x0,jac=True,method='L-BFGS-B',callback=cb,
             options={'maxiter':600,'maxls':35,'ftol':1e-12,'gtol':1e-7,'maxcor':25})
xf=best[1]; ff,cr,pf=calc(xf,False); a,nn,bb=unpack(xf)
print('Final',res.message,'iterations',res.nit,'objective',ff,'initial',f0,
      'max pole',max(abs(np.linalg.eigvals(a))))
np.savez('/work/optimized_linear.npz',a=a,n=nn,b=bb,C=cr,P=pf,objective=ff,
         initial_objective=f0,weights=weights)
# Realize the selected linear matrices as small-signal GRU units and retain all nonlinear source units.
D=np.load('/work/sources.npz')
H=44; scale=1e-5
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H)); bi=np.zeros((3,H)); bh=np.zeros((3,H))
V=np.zeros((8,H)); c=np.r_[D['A_c'],D['B_c']].copy()
wi[2,30:]=2*scale*nn; wh[2,30:,30:]=4*a-2*np.eye(14); bi[2,30:]=2*scale*bb
off=0; co=0
for j,p in enumerate(['A','B']):
    core=L[p+'_core']; k=len(core)
    ir=D[p+'_W_ih'].reshape(3,64,8); rr=D[p+'_W_hh'].reshape(3,64,64)
    wi[:,off:off+k]=ir[:,core]
    bi[:,off:off+k]=D[p+'_b_ih'].reshape(3,64)[:,core]
    bh[:,off:off+k]=D[p+'_b_hh'].reshape(3,64)[:,core]
    for gate in range(3):
        wh[gate,off:off+k,off:off+k]=rr[gate][np.ix_(core,core)]
        wh[gate,off:off+k,30:]=cr[co+gate*k:co+(gate+1)*k]/scale
    V[4*j:4*j+4,off:off+k]=D[p+'_V'][:,core]
    V[4*j:4*j+4,30:]=cr[co+3*k:co+3*k+4]/scale
    off+=k; co+=3*k+4
np.savez('/work/answer.npz',W_ih=wi.reshape(132,8),W_hh=wh.reshape(132,44),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
print('Saved /work/answer.npz; largest coefficient',max(np.max(np.abs(v)) for v in [wi,wh,bi,bh,V,c]))
