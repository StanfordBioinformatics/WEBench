# WHY: Construct three analytic 44-unit merges from weight-only state-space reductions,
# and generate public-law inputs solely for later EXECUTE validation.
import numpy as np
import scipy.linalg as la
from pathlib import Path
D=np.load('/work/sources.npz'); S=np.load('/work/structure.npz'); J=np.load('/work/linear_joint.npz')
L,U,C=J['L'],J['U'],J['C']
# First remove numerically unreachable directions by a weight-derived Krylov basis.
K=np.concatenate([np.linalg.matrix_power(L,t)@U for t in range(100)],axis=1)
Q0,sv,_=la.svd(K,full_matrices=False)
Q0=Q0[:,:16]
A=Q0.T@L@Q0; B=Q0.T@U[:,:8]; b=Q0.T@U[:,8]; Co=C@Q0
print('16-state weight residuals',np.linalg.norm(L@Q0-Q0@A),np.linalg.norm(U-Q0@(Q0.T@U)))
Qo=la.solve_discrete_lyapunov(A.T,Co.T@Co)
Pu=la.solve_discrete_lyapunov(A,np.column_stack([B,b])@np.column_stack([B,b]).T)
# Analytic stationary input autocovariances from the public law.
R=np.zeros((48,8,8))
varctrl=np.mean((np.arange(-64,65)/64)**2)
varnoise=np.mean(np.arange(16,65)*(np.arange(16,65)+1))/(3*64**2)
varpulse=np.mean((np.arange(32,65)/64)**2)
for lag in range(48):
    for ch in range(3):
        R[lag,ch,ch]=varctrl*np.mean(np.maximum(np.arange(8,49)-lag,0))/28
    if lag==0:
        for ch in range(3,6): R[lag,ch,ch]=varnoise
    f=np.mean(np.maximum(np.arange(1,4)-lag,0))/25
    R[lag,6:8,6:8]=f*varpulse*np.array([[1,.25],[.25,.75]])
forcing=B@R[0]@B.T
for lag in range(1,48):
    term=np.linalg.matrix_power(A,lag)@B@R[lag]@B.T
    forcing+=term+term.T
Plaw=la.solve_discrete_lyapunov(A,forcing)
# A bias-resolvent direction ensures that the matrix reduction also values constant forcing.
d=la.solve(np.eye(16)-A,b)
Plaw+=np.outer(d,d)
def balanced(P):
    ep,up=la.eigh((P+P.T)/2)
    rp=up@np.diag(np.sqrt(np.maximum(ep,0)))
    eq,uq=la.eigh((rp.T@Qo@rp + rp.T@Qo.T@rp)/2)
    order=np.argsort(eq)[::-1]
    sig=np.sqrt(np.maximum(eq[order],1e-30))
    T=rp@uq[:,order]/np.sqrt(sig)[None,:]
    Ti=np.linalg.inv(T)
    return T[:,:14],Ti[:14,:],sig
Tu,Su,hu=balanced(Pu)
Tl,Sl,hl=balanced(Plaw)
ep,up=la.eigh(Plaw); Tp=up[:,np.argsort(ep)[::-1][:14]]; Sp=Tp.T
def write_candidate(name,T,Ti):
    Ar=Ti@A@T; Br=Ti@B; br=Ti@b
    reconstruction=Q0@T
    scale=1e-4
    wi=np.zeros((3,44,8)); wh=np.zeros((3,44,44))
    bi=np.zeros((3,44)); bh=np.zeros((3,44)); v=np.zeros((8,44)); c=np.r_[D['A_c'],D['B_c']]
    # Shared approximate-linear coordinates: r=1, z=0, tiny tanh arguments.
    bi[0,:14]=40; bi[1,:14]=-40
    wi[2,:14]=scale*Br
    wh[2,:14,:14]=Ar
    bi[2,:14]=scale*br
    for pi,p in enumerate(['A','B']):
        nl,lin=S[p+'_nl'],S[p+'_lin']
        dst=np.arange(14+15*pi,29+15*pi)
        srcwi=D[p+'_W_ih'].reshape(3,64,8)
        srcwh=D[p+'_W_hh'].reshape(3,64,64)
        rec=reconstruction[49*pi:49*(pi+1)]/scale
        for g in range(3):
            wi[g,dst]=srcwi[g,nl]
            wh[g][np.ix_(dst,dst)]=srcwh[g][np.ix_(nl,nl)]
            wh[g][np.ix_(dst,np.arange(14))]=srcwh[g][np.ix_(nl,lin)]@rec
            bi[g,dst]=D[p+'_b_ih'].reshape(3,64)[g,nl]
            bh[g,dst]=D[p+'_b_hh'].reshape(3,64)[g,nl]
        rows=np.arange(4*pi,4*(pi+1))
        v[np.ix_(rows,np.arange(14))]=D[p+'_V'][:,lin]@rec
        v[np.ix_(rows,dst)]=D[p+'_V'][:,nl]
    arrays=dict(W_ih=wi.reshape(132,8),W_hh=wh.reshape(132,44),
                b_ih=bi.ravel(),b_hh=bh.ravel(),V=v,c=c)
    np.savez('/work/'+name+'.npz',**arrays)
    print(name,'spectral radius',max(abs(la.eigvals(Ar))),
          'max entry',max(np.max(abs(a)) for a in arrays.values()))
    np.savez('/work/'+name+'_reduction.npz',T=T,Ti=Ti,reconstruction=reconstruction,A=Ar,B=Br,b=br)
write_candidate('merge_uniform',Tu,Su)
write_candidate('merge_law',Tl,Sl)
write_candidate('merge_pod',Tp,Sp)
print('uniform Hankel values',hu)
print('law balancing values',hl)
np.savez('/work/reduction_base.npz',Q0=Q0,A=A,B=B,b=b,C=Co,Pu=Pu,Plaw=Plaw,Qo=Qo,R=R)
# Independent public-law sequences; no networks are evaluated here.
rng=np.random.default_rng(820731)
X=np.zeros((96,256,8),dtype=np.float64)
for i in range(len(X)):
    for ch in range(3):
        t=0
        while t<256:
            length=int(rng.integers(8,49)); val=int(rng.integers(-64,65))
            X[i,t:min(t+length,256),ch]=val/64
            t+=length
    for ch in range(3,6):
        amp=int(rng.integers(16,65))
        X[i,:,ch]=rng.integers(-amp,amp+1,size=256)/64
    t=0
    while t<256:
        if rng.random()<1/24:
            length=int(rng.integers(1,4))
            val=int(rng.integers(32,65))*int(rng.choice([-1,1]))
            mult=int(rng.choice([1,-1,0],p=[.5,.25,.25]))
            X[i,t:min(t+length,256),6]=val/64
            X[i,t:min(t+length,256),7]=mult*val/64
            t+=length
        else: t+=1
np.save('/work/validation_inputs.npy',X)
for batch in range(24):
    np.save('/work/inputs_%02d.npy'%batch,X[4*batch:4*batch+4])
Path('/work/answer.npz').write_bytes(Path('/work/merge_law.npz').read_bytes())
