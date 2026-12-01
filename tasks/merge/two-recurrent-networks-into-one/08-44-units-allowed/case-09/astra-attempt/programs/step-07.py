# WHY: Finish the same weight-only matrix optimization with analytic preconditioning; save a frozen candidate before any behavioral validation.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
from scipy.optimize import minimize
J=np.load('/work/joint.npz'); O=np.load('/work/optimized_linear.npz'); L=np.load('/work/linear_analysis.npz')
m,n,b=J['m'],J['n'],J['b']; weights=O['weights']; C=weights[:,None]*J['c']
rho=.99; sq=np.sqrt(1-rho*rho)
cov=np.zeros((48,9,9)); cov[:,:8,:8]=J['cov'][:48]; cov[0,8,8]=1.
def matrices(F):
    a,nn,bb=F[:,:14],F[:,14:22],F[:,22]
    A=np.zeros((31,31)); B=np.zeros((31,9))
    A[:16,:16]=m; A[16:30,16:30]=a
    A[:16,30]=rho*b; A[16:30,30]=rho*bb; A[30,30]=rho
    B[:16,:8]=n; B[16:30,:8]=nn
    B[:16,8]=sq*b; B[16:30,8]=sq*bb; B[30,8]=sq
    return A,B
def calc(F,grad=True):
    A,B=matrices(F)
    powers=[np.eye(31)]; XX=[B@rr@B.T for rr in cov]; S=XX[0].copy()
    for k in range(1,48):
        powers.append(powers[-1]@A)
        v=powers[k]@XX[k]; S+=v+v.T
    P=solve_discrete_lyapunov(A,S); P=(P+P.T)/2
    cr=np.linalg.solve(P[16:30,16:30],(C@P[:16,16:30]).T).T
    ce=np.c_[C,-cr,np.zeros((len(C),1))]
    loss=np.sum((ce@P)*ce)
    if not grad:return loss,cr/weights[:,None],P
    Q=solve_discrete_lyapunov(A.T,ce.T@ce); Q=(Q+Q.T)/2
    ga=2*Q@A@P; gb=2*Q@B@cov[0]; gp=np.zeros((31,31))
    for k in range(47,0,-1):
        gp+=2*Q@XX[k]; ga+=powers[k-1].T@gp; gp=gp@A.T
        gb+=2*(powers[k].T@Q+Q@powers[k])@B@cov[k]
    g=np.c_[ga[16:30,16:30],gb[16:30,:8],rho*ga[16:30,30]+sq*gb[16:30,8]]
    return loss,g
def invroot(A):
    ev,u=np.linalg.eigh((A+A.T)/2)
    return (u/np.sqrt(np.maximum(ev,max(ev)*1e-10)))@u.T
F=np.c_[O['a'],O['n'],O['b']]
start=float(O['objective'])
for stage in range(3):
    f,cr,P=calc(F,False)
    a,nn=F[:,:14],F[:,14:22]
    Qr=solve_discrete_lyapunov(a.T,(cr*weights[:,None]).T@(cr*weights[:,None]))
    features=np.zeros((23,23)); features[:14,:14]=P[16:30,16:30]
    cross=np.zeros((14,8)); ap=np.eye(14)
    for k in range(1,48):
        cross+=ap@nn@cov[k,:8,:8]; ap=ap@a
    features[:14,14:22]=cross; features[14:22,:14]=cross.T
    features[14:22,14:22]=cov[0,:8,:8]
    features[:14,22]=rho*P[16:30,30]; features[22,:14]=features[:14,22]
    features[22,22]=1.
    left=invroot(Qr); right=invroot(features); base=F.copy()
    best=[f,F.copy()]; ct=[0]
    def fun(z):
        zz=z.reshape(14,23); ff=base+left@zz@right
        if max(abs(np.linalg.eigvals(ff[:,:14])))>=.9998:
            return 1e4+np.dot(z,z),2*z
        value,g=calc(ff)
        if value<best[0]:best[:]=[value,ff.copy()]
        return value,(left.T@g@right.T).ravel()
    def callback(z):
        ct[0]+=1
        if ct[0]%100==0:print('stage',stage,'iteration',ct[0],'best algebraic objective',best[0],flush=True)
    res=minimize(fun,np.zeros(322),jac=True,method='L-BFGS-B',callback=callback,
                 options={'maxiter':800,'maxls':35,'ftol':2e-12,'gtol':2e-7,'maxcor':30})
    F=best[1]
    print('stage complete',stage,res.message,'objective',best[0],flush=True)
ff,cr,P=calc(F,False)
a,nn,bb=F[:,:14],F[:,14:22],F[:,22]
np.savez('/work/frozen_linear.npz',a=a,n=nn,b=bb,C=cr,P=P,objective=ff,weights=weights)
D=np.load('/work/sources.npz'); H=44; scale=1e-5
wi=np.zeros((3,H,8)); wh=np.zeros((3,H,H)); bi=np.zeros((3,H)); bh=np.zeros((3,H))
V=np.zeros((8,H)); c=np.r_[D['A_c'],D['B_c']].copy()
wi[2,30:]=2*scale*nn; wh[2,30:,30:]=4*a-2*np.eye(14); bi[2,30:]=2*scale*bb
off=0; co=0
for j,p in enumerate(['A','B']):
    core=L[p+'_core']; k=len(core)
    wi[:,off:off+k]=D[p+'_W_ih'].reshape(3,64,8)[:,core]
    bi[:,off:off+k]=D[p+'_b_ih'].reshape(3,64)[:,core]
    bh[:,off:off+k]=D[p+'_b_hh'].reshape(3,64)[:,core]
    rr=D[p+'_W_hh'].reshape(3,64,64)
    for gate in range(3):
        wh[gate,off:off+k,off:off+k]=rr[gate][np.ix_(core,core)]
        wh[gate,off:off+k,30:]=cr[co+gate*k:co+(gate+1)*k]/scale
    V[4*j:4*j+4,off:off+k]=D[p+'_V'][:,core]
    V[4*j:4*j+4,30:]=cr[co+3*k:co+3*k+4]/scale
    off+=k; co+=3*k+4
np.savez('/work/answer.npz',W_ih=wi.reshape(132,8),W_hh=wh.reshape(132,44),
         b_ih=bi.ravel(),b_hh=bh.ravel(),V=V,c=c)
import hashlib
digest=hashlib.sha256(open('/work/answer.npz','rb').read()).hexdigest()
open('/work/frozen_sha256.txt','w').write(digest)
print('FROZEN',digest,'objective',ff,'previous',start,'maximum pole',max(abs(np.linalg.eigvals(a))))
