# WHY: Correct the algebraic gradient and optimize channel shifts using only weight-tensor contraction errors.
import os, sys, subprocess
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
old=open('/work/compress_design.py').read()
old=old.replace("grad=4*((Bw.T@Bw)*Kd)@C-4*((Hw.T@Bw)*Ed).T@X",
                "grad=2*((Bw.T@Bw)*Kd)@C-2*((Hw.T@Bw)*Ed).T@X")
old=old.replace("rng=np.random.default_rng(seed)\n    if seed==-1:",
                "rng=np.random.default_rng(max(seed,0))\n    if seed==-1:")
open('/work/compress_design.py','w').write(old)
code=r'''
import numpy as np
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.linalg import cho_factor, cho_solve
import math, sys, time
from compress_design import S, X, Xinv, R, A, b, H, Hw, ow, cs, powers, const_by, const, ridge, initial, delta, delta0

def coefficients(d):
    d=np.asarray(d)
    phi=np.exp(-d*d/2)/np.sqrt(2*np.pi)
    he=[np.ones_like(d),-d]
    for m in range(2,8):
        he.append((-d)*he[-1]-(m-1)*he[-2])
    c=[ndtr(d)]; deriv=[phi]
    for n in range(2,9):
        fac=np.sqrt(float(math.factorial(n)))
        c.append(phi*he[n-2]/fac)
        deriv.append(phi*he[n-1]/fac)
    mean=phi+d*ndtr(d)
    var=(1+d*d)*ndtr(d)+d*phi-mean*mean
    rem=np.maximum(var-sum(t*t for t in c),1e-12)
    drem=2*mean*(1-ndtr(d))-2*sum(t*dt for t,dt in zip(c,deriv))
    c.append(np.sqrt(rem));deriv.append(drem/(2*np.sqrt(rem)))
    return np.stack(c),np.stack(deriv)

def calc2(z,details=False):
    raw=z[:24*128].reshape(24,128)
    d=z[24*128:]
    lens=np.linalg.norm(raw,axis=1,keepdims=True)
    C=raw/lens
    ct,dt=coefficients(d)
    Q=C@C.T; V=X@C.T
    K=np.zeros((24,24)); E=np.zeros((128,24))
    Kd=np.zeros_like(K);Ed=np.zeros_like(E)
    for n,c,t in zip(powers,cs,ct):
        K+=(t[:,None]*t[None,:])*Q**n
        E+=(c[:,None]*t[None,:])*V**n
        Kd+=(n*t[:,None]*t[None,:])*Q**(n-1)
        Ed+=(n*c[:,None]*t[None,:])*V**(n-1)
    cross=Hw@E
    factor=cho_factor(K+ridge*np.eye(24),lower=True,check_finite=False)
    Bw=cho_solve(factor,cross.T,check_finite=False).T
    BB=Bw.T@Bw; HB=Hw.T@Bw
    loss=const-np.sum(Bw*cross)
    gc=2*(BB*Kd)@C-2*(HB*Ed).T@X
    gc=(gc-C*np.sum(gc*C,axis=1,keepdims=True))/lens
    gd=np.zeros(24)
    for n,c,t,dt0 in zip(powers,cs,ct,dt):
        gd+=2*dt0*((BB*Q**n)@t-np.sum(HB*(c[:,None]*V**n),axis=0))
    if details:
        errors=[]
        for n,c,t,base in zip(powers,cs,ct,const_by):
            err=base+np.sum(BB*(t[:,None]*t[None,:])*Q**n)-2*np.sum(HB*(c[:,None]*t[None,:])*V**n)
            errors.append(float(err))
        return loss,C,Bw/ow[:,None],d,np.array(errors)
    return loss/const,np.concatenate((gc.ravel(),gd))/const

def save(C,B,d,path):
    P=C@Xinv
    cw=(P@A).reshape(24,128,7,1)
    cb=P@b+d
    m=np.exp(-delta*delta/2)/np.sqrt(2*np.pi)+delta*ndtr(delta)
    mc=np.exp(-d*d/2)/np.sqrt(2*np.pi)+d*ndtr(d)
    fb=S['fc1_b']+H@m-B@mc
    np.savez(path,conv6_w=cw,conv6_b=cb,fc1_w=B,fc1_b=fb)
    return P

if __name__=='__main__':
    seeds=[int(s) for s in sys.argv[1:]] or list(range(12))
    bounds=[(None,None)]*(24*128)+[(-1.0,2.5)]*24
    z=np.concatenate((initial(seeds[0]).ravel(),np.full(24,0.3)))
    rng=np.random.default_rng(123)
    for which in ['directions','shifts','both']:
        v=rng.normal(size=z.size)
        if which=='directions':v[-24:]=0
        if which=='shifts':v[:-24]=0
        v/=np.linalg.norm(v)
        f,g=calc2(z);eps=1e-5
        fd=(calc2(z+eps*v)[0]-calc2(z-eps*v)[0])/(2*eps)
        print('gradient check',which,fd,float(g@v),flush=True)
    for seed in seeds:
        t0=time.time()
        shift=[delta0,0.35,0.7][max(seed,0)%3]
        z=np.concatenate((initial(seed).ravel(),np.full(24,shift)))
        before=calc2(z)[0]
        res=minimize(calc2,z,jac=True,method='L-BFGS-B',bounds=bounds,
                     options={'maxiter':1600,'maxls':40,'ftol':2e-12,'gtol':1e-7,'maxcor':24})
        loss,C,B,d,errors=calc2(res.x,True)
        P=save(C,B,d,f'/work/tensor_shift_{seed}.npz')
        np.savez(f'/work/factors_shift_{seed}.npz',C=C,B=B,P=P,d=d,loss=loss,errors=errors,
                 target_norms=const_by,objective=loss/const)
        print('seed',seed,'initial',before,'final',loss/const,'iterations',res.nit,
              'seconds',time.time()-t0,'status',res.message,flush=True)
        print('tensor relative squared residuals',errors/const_by,flush=True)
        print('shift quantiles',np.percentile(d,[0,25,50,75,100]),'Bnorm',np.linalg.norm(B),flush=True)
'''
open('/work/compress_shift.py','w').write(code)
p=subprocess.run([sys.executable,'/work/compress_shift.py','0','1','2','3','4','5','6','7','8','9','10','11','-1'],text=True,capture_output=True)
print(p.stdout);print(p.stderr);print("returncode",p.returncode)
