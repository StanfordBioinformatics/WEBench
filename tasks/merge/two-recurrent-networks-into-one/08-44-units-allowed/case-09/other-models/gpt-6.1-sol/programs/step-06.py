# WHY: Construct two merged GRUs from weight-only linear reductions; refine one using analytical covariance/Lyapunov calculations, never network examples.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
import numpy as np
from scipy.linalg import block_diag, solve_discrete_lyapunov
from scipy.optimize import minimize
D=np.load('/work/joint_reduction.npz')
Rdata=np.load('/work/reduction_models.npz')
F,G,L=[D[k] for k in ['F','G','L']]
R=np.zeros((48,9,9)); R[:,:8,:8]=Rdata['R']; R[0,8,8]=.25
Af=F; Bf=G
A0=Rdata['colored_mean4_A']; B0=Rdata['colored_mean4_B']; C0=Rdata['colored_mean4_C']
def pack(A,B,C): return np.concatenate([A.ravel(),B.ravel(),C.ravel()])
def unpack(v):
    return v[:196].reshape(14,14),v[196:322].reshape(14,9),v[322:].reshape(98,14)
# Exact stationary covariance of a linear matrix model with the analytic finite-lag input covariance.
def obj(v, getgrad=True):
    A,B,Cr=unpack(v)
    ev,V=np.linalg.eig(A)
    imax=np.argmax(abs(ev)); rho=abs(ev[imax])
    if rho>=.999:
        w=np.linalg.inv(V)[imax]
        drho=np.real((np.conj(ev[imax])/rho)*np.outer(w,V[:,imax]))
        grad=np.zeros_like(v); grad[:196]=(2e5*(rho-.995)*drho).ravel()
        return 100.+1e5*(rho-.995)**2,grad
    S=block_diag(F,A)
    K=np.concatenate([G,B],axis=0)
    C=np.concatenate([L,-Cr],axis=1)
    powers=[K]
    for j in range(1,47): powers.append(S@powers[-1])
    H=sum(powers[j]@R[j+1] for j in range(47))
    J=K@R[0]@K.T+S@H@K.T+K@H.T@S.T
    P=solve_discrete_lyapunov(S,(J+J.T)/2)
    Q=solve_discrete_lyapunov(S.T,C.T@C)
    loss=float(np.sum((C@P)*C))
    gC=2*C@P
    gS=2*Q@S@P+2*Q@K@H.T
    gK=2*Q@K@R[0]+2*Q@S@H
    gH=2*S.T@Q@K
    adj=np.zeros_like(K)
    for j in range(46,-1,-1):
        if j<46:
            gS+=adj@powers[j].T
            adj=S.T@adj
        adj+=gH@R[j+1].T
    gK+=adj
    # Also preserve the affine forcing's DC contribution.
    u=K[:,8]
    m=np.linalg.solve(np.eye(30)-S,u)
    e=C@m
    loss+=float(e@e)
    gC+=2*np.outer(e,m)
    a=np.linalg.solve((np.eye(30)-S).T,2*C.T@e)
    gS+=np.outer(a,m)
    gK[:,8]+=a
    if rho>.995:
        w=np.linalg.inv(V)[imax]
        drho=np.real((np.conj(ev[imax])/rho)*np.outer(w,V[:,imax]))
        loss+=1e5*(rho-.995)**2
        gS[16:,16:]+=2e5*(rho-.995)*drho
    grad=pack(gS[16:,16:],gK[16:],-gC[:,16:])
    return loss,grad

v0=pack(A0,B0,C0)
f0,g0=obj(v0)
rng=np.random.default_rng(221)
print('Initial weight objective',f0,'gradient norm',np.linalg.norm(g0))
for j in rng.choice(len(v0),6,replace=False):
    step=1e-6
    vp=v0.copy(); vm=v0.copy(); vp[j]+=step; vm[j]-=step
    num=(obj(vp)[0]-obj(vm)[0])/(2*step)
    print('gradient check',int(j),g0[j],num)
calls=[0]
def cb(v):
    calls[0]+=1
    if calls[0]%100==0: print('Iteration',calls[0],'weight objective',obj(v)[0],flush=True)
res=minimize(obj,v0,method='L-BFGS-B',jac=True,callback=cb,
             options={'maxiter':1400,'maxls':35,'ftol':1e-13,'gtol':2e-7,'maxcor':30})
A1,B1,C1=unpack(res.x)
print('Optimization',res.message,'iterations',res.nit,'weight objective',res.fun,
      'rho',np.max(abs(np.linalg.eigvals(A1))))
np.savez('/work/optimized_reduction.npz',A=A1,B=B1,C=C1,objective=res.fun)

# Preserve source nonlinear cores, and replace only their autonomous near-linear drivers.
def build(path,A,B,C,scale=1e-5):
    src=np.load('/work/sources.npz'); ana=np.load('/work/linear_analysis.npz')
    wi=np.zeros((132,8)); wh=np.zeros((132,44))
    bi=np.zeros(132); bh=np.zeros(132); v=np.zeros((8,44))
    c=np.concatenate([src['A_c'],src['B_c']])
    pos=0; coff=0
    for p in ['A','B']:
        core=ana[p+'_core']; nc=len(core)
        inds=np.arange(pos,pos+nc); out=slice(0,4) if p=='A' else slice(4,8)
        for gate in range(3):
            dst=inds+44*gate; rows=core+64*gate
            wi[dst]=src[p+'_W_ih'][rows]
            bi[dst]=src[p+'_b_ih'][rows]; bh[dst]=src[p+'_b_hh'][rows]
            wh[np.ix_(dst,inds)]=src[p+'_W_hh'][np.ix_(rows,core)]
            wh[np.ix_(dst,np.arange(30,44))]=C[coff+4+gate*nc:coff+4+(gate+1)*nc]/scale
        v[out,pos:pos+nc]=src[p+'_V'][:,core]
        v[out,30:44]=C[coff:coff+4]/scale
        pos+=nc; coff+=4+3*nc
    shared=np.arange(30,44); rows=88+shared
    wi[rows]=2*scale*B[:,:8]; bi[rows]=2*scale*B[:,8]
    wh[np.ix_(rows,shared)]=4*(A-.5*np.eye(14))
    arr=dict(W_ih=wi,W_hh=wh,b_ih=bi,b_hh=bh,V=v,c=c)
    np.savez(path,**arr)
    print(path,'max parameter',max(np.max(abs(x)) for x in arr.values()))
build('/work/balanced.npz',A0,B0,C0)
build('/work/answer.npz',A1,B1,C1)
# Save the fixed construction routine for reproducibility.
import inspect
# Record all design ingredients rather than executing any source on inputs.
np.savez('/work/design_initial.npz',A=A0,B=B0,C=C0)
