# WHY: Optimize a robust, multi-metric weight-tensor objective, including analytic BN-based mean correction.
import os,sys,subprocess
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
code=r'''
import numpy as np, sys, time
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve
from scipy.special import ndtr
from compress_design import S, X, Xinv, R, Rdirect, A, b, H, Hw, ow, cs, powers, ridge, initial, delta, delta0
from compress_shift import coefficients

Rstat=np.load('/work/weight_metric.npz')['R']
Rs=[Rdirect,R,Rstat]
weights=np.array([0.25,0.5,0.25])
Xs=[];maps=[]
HH=Hw.T@Hw
bases=[]
for rm in Rs:
    ev,u=np.linalg.eigh(rm)
    xm=u*np.sqrt(np.maximum(ev,1e-10))
    Xs.append(xm);maps.append(Xinv@xm)
    bases.append(np.array([np.sum(HH*(c[:,None]*c[None,:])*rm**n) for n,c in zip(powers,cs)]))
bases=np.array(bases)
const_by=weights@bases
const=const_by.sum()
source_mean=np.exp(-delta*delta/2)/np.sqrt(2*np.pi)+delta*ndtr(delta)

def calc(z,details=False):
    raw=z[:3072].reshape(24,128)
    d=z[3072:]
    rn=np.linalg.norm(raw,axis=1,keepdims=True)
    C=raw/rn
    cache=[]
    K=np.zeros((24,24));E=np.zeros((128,24))
    means=[]
    for wm,xm,mp in zip(weights,Xs,maps):
        Vraw=C@mp
        sg=np.linalg.norm(Vraw,axis=1)
        U=Vraw/sg[:,None]
        dn=d/sg
        ct,dt=coefficients(dn)
        tt=ct*sg[None,:]
        Q=U@U.T;V=xm@U.T
        km=np.zeros_like(K);em=np.zeros_like(E)
        kd=np.zeros_like(K);ed=np.zeros_like(E)
        for n,c,t in zip(powers,cs,tt):
            km+=(t[:,None]*t[None,:])*Q**n
            em+=(c[:,None]*t[None,:])*V**n
            kd+=(n*t[:,None]*t[None,:])*Q**(n-1)
            ed+=(n*c[:,None]*t[None,:])*V**(n-1)
        ph=np.exp(-dn*dn/2)/np.sqrt(2*np.pi)
        mc=sg*(ph+dn*ndtr(dn))
        means.append(mc)
        K+=wm*km;E+=wm*em
        cache.append((sg,U,dn,ct,dt,tt,Q,V,km,em,kd,ed,ph))
    means=np.array(means)
    mean0=weights@means
    diff=means-mean0
    Kmean=(diff.T*weights)@diff
    K+=Kmean
    cross=Hw@E
    fac=cho_factor(K+ridge*np.eye(24),lower=True,check_finite=False)
    Bw=cho_solve(fac,cross.T,check_finite=False).T
    BB=Bw.T@Bw;HB=Hw.T@Bw
    loss=const-np.sum(Bw*cross)
    gc=np.zeros_like(C);gd=np.zeros(24)
    per=[]
    for im,(wm,xm,mp,cc) in enumerate(zip(weights,Xs,maps,cache)):
        sg,U,dn,ct,dt,tt,Q,V,km,em,kd,ed,ph=cc
        gu=2*(BB*kd)@U-2*(HB*ed).T@xm
        gs=np.zeros(24);gdm=np.zeros(24)
        for n,c,t,ct0,dt0 in zip(powers,cs,tt,ct,dt):
            gt=2*((BB*Q**n)@t-np.sum(HB*(c[:,None]*V**n),axis=0))
            gs+=gt*(ct0-dn*dt0)
            gdm+=gt*dt0
        gm=2*(BB@diff[im])
        gs+=gm*ph
        gdm+=gm*ndtr(dn)
        gvr=(gu-U*np.sum(gu*U,axis=1,keepdims=True))/sg[:,None]+gs[:,None]*U
        gc+=wm*gvr@mp.T
        gd+=wm*gdm
        if details:
            er=[]
            for n,c,t,base in zip(powers,cs,tt,bases[im]):
                er.append(base+np.sum(BB*(t[:,None]*t[None,:])*Q**n)-2*np.sum(HB*(c[:,None]*t[None,:])*V**n))
            per.append(er)
    gc=(gc-C*np.sum(gc*C,axis=1,keepdims=True))/rn
    if details:
        return loss,C,Bw/ow[:,None],d,mean0,np.array(per),np.sum(BB*Kmean),means
    return loss/const,np.concatenate((gc.ravel(),gd))/const

def save(C,B,d,mean0,path):
    P=C@Xinv
    np.savez(path,conv6_w=(P@A).reshape(24,128,7,1),conv6_b=P@b+d,
             fc1_w=B,fc1_b=S['fc1_b']+H@source_mean-B@mean0)
    return P

if __name__=='__main__':
    seeds=[int(s) for s in sys.argv[1:]] or list(range(8))
    bounds=[(None,None)]*3072+[(-1.,2.5)]*24
    z=np.concatenate((initial(max(seeds[0],0)).ravel(),np.full(24,.3)))
    rg=np.random.default_rng(123)
    for which in ['directions','shifts','both']:
        v=rg.normal(size=len(z))
        if which=='directions':v[-24:]=0
        if which=='shifts':v[:-24]=0
        v/=np.linalg.norm(v)
        f,g=calc(z);ep=1e-5
        fd=(calc(z+ep*v)[0]-calc(z-ep*v)[0])/(2*ep)
        print('gradient check',which,fd,g@v,flush=True)
    for seed in seeds:
        t0=time.time()
        if seed==-2:
            q=np.load('/work/factors_shift_7.npz')
            z=np.concatenate((q['C'].ravel(),q['d']))
        else:
            z=np.concatenate((initial(seed).ravel(),np.full(24,[delta0,.35,.7][max(seed,0)%3])))
        before=calc(z)[0]
        res=minimize(calc,z,jac=True,method='L-BFGS-B',bounds=bounds,
                     options={'maxiter':1300,'maxls':40,'ftol':2e-12,'gtol':1e-7,'maxcor':24})
        loss,C,B,d,mean0,errors,meanloss,means=calc(res.x,True)
        P=save(C,B,d,mean0,f'/work/robust_{seed}.npz')
        np.savez(f'/work/robust_factors_{seed}.npz',C=C,B=B,P=P,d=d,mean0=mean0,
                 loss=loss,errors=errors,target_norms=const_by,objective=loss/const,meanloss=meanloss)
        print('seed',seed,'initial',before,'final',loss/const,'iterations',res.nit,
              'seconds',time.time()-t0,'status',res.message,flush=True)
        print('per-metric tensor losses',errors.sum(axis=1)/bases.sum(axis=1),'mean term',meanloss/const,flush=True)
        print('shift quantiles',np.percentile(d,[0,25,50,75,100]),flush=True)
        print('metric variance ranges',[(float(np.min(np.sum((C@mp)**2,axis=1))),float(np.max(np.sum((C@mp)**2,axis=1)))) for mp in maps],flush=True)
'''
open('/work/compress_robust.py','w').write(code)
p=subprocess.run([sys.executable,'/work/compress_robust.py','-2','0','1','2','3','4','5','6','7','8','9','10','11'],text=True,capture_output=True)
print(p.stdout);print(p.stderr);print("returncode",p.returncode)
