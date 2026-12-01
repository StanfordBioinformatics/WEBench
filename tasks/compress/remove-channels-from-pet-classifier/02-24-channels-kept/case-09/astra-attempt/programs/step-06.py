# WHY: Implement and optimize a weight-only tensor factorization; no examples, network outputs, or activations are used.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code = r'''
import numpy as np
from scipy.special import ndtr
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
import math, json, sys, time

S=np.load('/work/source_weights.npz')
M=np.load('/work/weight_metric.npz')
gam=S['bn6_gamma']; beta=S['bn6_beta']
std=np.sqrt(S['bn6_var']+1e-5)
A=(S['conv6_w']/std[:,None,None,None]).reshape(128,-1)
b=(S['conv6_b']-S['bn6_mean'])/std
G=A@A.T
Rdirect=G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:])
R=0.5*Rdirect+0.5*M['R']
ev,U=np.linalg.eigh(R)
ev=np.maximum(ev,1e-10)
X=U*np.sqrt(ev)
Xinv=(U/np.sqrt(ev)).T
F=S['fc1_w']
H=F*gam[None,:]
importance=np.sum(H*H,axis=0)
delta=beta/gam
delta0=np.sum(importance*delta)/np.sum(importance)
# Modest outgoing-coordinate weighting derived only from the fixed fc2 weights.
ow=np.sum(S['fc2_w']**2,axis=0)
ow=np.sqrt(0.5+0.5*ow/ow.mean())
Hw=H*ow[:,None]

def coeffs(d):
    d=np.asarray(d)
    phi=np.exp(-d*d/2)/np.sqrt(2*np.pi)
    cs=[ndtr(d)]
    he0=np.ones_like(d); he1=-d
    for n in range(2,9):
        if n==2: he=he0
        elif n==3: he=he1
        else:
            he=(-d)*he1-(n-3)*he0
            he0,he1=he1,he
        cs.append(phi*he/np.sqrt(float(math.factorial(n))))
    # A final high-order tensor accounts for the unused coefficient norm.
    mean=phi+d*ndtr(d)
    var=(1+d*d)*ndtr(d)+d*phi-mean*mean
    rem=np.maximum(var-sum(c*c for c in cs),0.)
    cs.append(np.sqrt(rem))
    return np.stack(cs)

powers=np.array(list(range(1,9))+[16])
cs=coeffs(delta)
ct=coeffs(np.asarray(delta0))
HH=Hw.T@Hw
const_by=np.array([np.sum(HH*(c[:,None]*c[None,:])*(R**n)) for n,c in zip(powers,cs)])
const=const_by.sum()
ridge=1e-5

def calc(z, need_details=False):
    raw=z.reshape(24,128)
    lens=np.linalg.norm(raw,axis=1,keepdims=True)
    C=raw/lens
    Q=C@C.T
    V=X@C.T
    K=np.zeros((24,24)); E=np.zeros((128,24))
    Kd=np.zeros_like(K); Ed=np.zeros_like(E)
    for n,c,t in zip(powers,cs,ct):
        K+=(t*t)*Q**n
        E+=(t*c[:,None])*V**n
        Kd+=(n*t*t)*Q**(n-1)
        Ed+=(n*t*c[:,None])*V**(n-1)
    factor=cho_factor(K+ridge*np.eye(24),lower=True,check_finite=False)
    cross=Hw@E
    Bw=cho_solve(factor,cross.T,check_finite=False).T
    loss=const-np.sum(Bw*cross)
    grad=4*((Bw.T@Bw)*Kd)@C-4*((Hw.T@Bw)*Ed).T@X
    grad=(grad-C*np.sum(grad*C,axis=1,keepdims=True))/lens
    if need_details:
        errors=[]
        for n,c,t,base in zip(powers,cs,ct,const_by):
            target=Hw*c[None,:]
            err=base+t*t*np.sum((Bw.T@Bw)*Q**n)-2*t*np.sum((target.T@Bw)*V**n)
            errors.append(float(err))
        return loss,C,Bw/ow[:,None],np.array(errors)
    return loss/const,grad.ravel()/const

def initial(seed):
    rng=np.random.default_rng(seed)
    if seed==-1:
        _,_,vt=np.linalg.svd(Hw@X,full_matrices=False)
        return np.concatenate((vt[:12],-vt[:12]),axis=0)
    weights=importance/importance.sum()
    centers=[int(rng.choice(128,p=weights))]
    dist=np.maximum(0.,1.-R[:,centers[0]])
    for j in range(1,24):
        p=weights*dist*dist
        centers.append(int(rng.choice(128,p=p/p.sum())))
        dist=np.minimum(dist,np.maximum(0.,1.-R[:,centers[-1]]))
    C=X[centers].copy()
    for it in range(80):
        assign=np.argmax(X@C.T,axis=1)
        new=C.copy()
        for j in range(24):
            ids=np.flatnonzero(assign==j)
            if len(ids):
                new[j]=(weights[ids,None]*X[ids]).sum(axis=0)
            else:
                score=weights*(1-np.max(X@C.T,axis=1))**2
                new[j]=X[int(np.argmax(score))]
        new/=np.linalg.norm(new,axis=1,keepdims=True)
        if np.max(np.abs(new-C))<1e-10: break
        C=new
    return C

def save_candidate(C,B,path):
    P=C@Xinv
    cw=(P@A).reshape(24,128,7,1)
    cb=P@b+delta0
    phi=np.exp(-delta*delta/2)/np.sqrt(2*np.pi)
    m=phi+delta*ndtr(delta)
    m0=np.exp(-delta0*delta0/2)/np.sqrt(2*np.pi)+delta0*ndtr(delta0)
    fb=S['fc1_b']+H@m-B.sum(axis=1)*m0
    np.savez(path,conv6_w=cw.astype(np.float64),conv6_b=cb.astype(np.float64),
             fc1_w=B.astype(np.float64),fc1_b=fb.astype(np.float64))
    return P

if __name__=='__main__':
    seeds=[int(s) for s in sys.argv[1:]] or [0,1,2,-1]
    print('delta0',delta0,'weight tensor target norms squared',const_by,flush=True)
    # A finite-difference check of the algebraic objective gradient only.
    z=initial(seeds[0]).ravel()
    v=np.random.default_rng(123).normal(size=z.size);v/=np.linalg.norm(v)
    f,g=calc(z); eps=1e-5
    fd=(calc(z+eps*v)[0]-calc(z-eps*v)[0])/(2*eps)
    print('tensor-objective gradient check',fd,np.dot(g,v),flush=True)
    for seed in seeds:
        t0=time.time()
        z=initial(seed).ravel()
        before=calc(z)[0]
        res=minimize(calc,z,jac=True,method='L-BFGS-B',
                     options={'maxiter':1100,'maxls':40,'ftol':1e-12,'gtol':2e-7,'maxcor':18})
        loss,C,B,errors=calc(res.x,True)
        P=save_candidate(C,B,f'/work/tensor_{seed}.npz')
        np.savez(f'/work/factors_{seed}.npz',C=C,B=B,P=P,loss=loss,errors=errors,
                 target_norms=const_by,objective=loss/const)
        print('seed',seed,'initial',before,'final',loss/const,'iterations',res.nit,
              'seconds',time.time()-t0,'status',res.message,flush=True)
        print('tensor relative squared residuals',errors/const_by,flush=True)
        print('coefficient norm range',np.min(np.linalg.norm(P,axis=1)),
              np.max(np.linalg.norm(P,axis=1)),'bias norm',np.linalg.norm(np.load(f'/work/tensor_{seed}.npz')['fc1_b']),flush=True)
'''
open('/work/compress_design.py','w').write(code)
import subprocess
p=subprocess.run([sys.executable if False else '/usr/local/bin/python','/work/compress_design.py','0','1','2','-1'],text=True,capture_output=True)
print(p.stdout)
print(p.stderr)
print("returncode",p.returncode)
