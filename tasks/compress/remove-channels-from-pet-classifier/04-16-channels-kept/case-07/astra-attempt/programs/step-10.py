# WHY: Refine the weight-only factorisation using explicit pooled linear and quadratic weight tensors.
from pathlib import Path
import numpy as np,sys,time,glob
code=r'''
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from scipy.optimize import minimize
from scipy.special import ndtr
import factorize as old
import factorize_multi as multi
S=old.S;Vsource=old.Vsource;H=old.H;Y=old.Y;ts=old.ts;As=old.As
lam=old.lam;N=old.N;ridge=old.ridge
rank=48
U=multi.U
invU=multi.invU[:rank]
Cs=multi.Cs
weights=multi.weights
sp=np.load('/work/spatial_tensors.npz')
pool_linear=multi.pool_linear
meanweight=multi.meanweight
pw=sp['weights']/pool_linear
raw=np.load('/work/spatial_blocks.npy')
transport=sp['transport']
Rs=[];Ps=[];RLs=[];PLs=[];Rblocks=[];Pblocks=[];Kss=np.zeros((128,128))
for m,C in enumerate(Cs):
    blocks=raw if m==0 else np.matmul(np.matmul(transport,raw),transport.T)
    L=np.einsum('r,rij->ij',pw,blocks)
    Q2=np.einsum('r,rij->ij',pw,blocks**2)
    Rb=np.matmul(invU,blocks)
    Pb=np.matmul(Rb,invU.T)
    Rblocks.append(Rb);Pblocks.append(Pb)
    RLs.append(invU@L);PLs.append(invU@L@invU.T)
    Rs.append(invU@C);Ps.append(invU@C@invU.T)
    K=As[0,:,None]*As[0,None,:]*L+As[1,:,None]*As[1,None,:]*Q2
    K+=sum(lam[n]*As[n,:,None]*As[n,None,:]*C**(n+1) for n in range(2,N))
    Kss+=weights[m]*K
del raw,blocks,Rb,Pb
constant=np.sum(Y*Kss)
def unpack(x):
    X=x[:16*rank].reshape(16,rank)
    norm=np.linalg.norm(X,axis=1,keepdims=True)
    return X/norm,x[16*rank:],norm
def evaluate(x,detail=False):
    B,t,norm=unpack(x)
    Ks=np.zeros((16,128));Kc=np.zeros((16,16));caches=[];means=[]
    for m,w in enumerate(weights):
        Z=B@Rs[m];D=B@Ps[m]@B.T
        sd=np.sqrt(np.maximum(np.diag(D),1e-12));r=t/sd
        A=old.coeff(r);Ad=old.coeff(r,True)
        exponents=np.arange(N)[:,None]
        bc=A*sd[None,:]**(-exponents)
        dct=Ad*sd[None,:]**(-exponents-1)
        dcs=(-exponents*A-r[None,:]*Ad)*sd[None,:]**(-exponents-1)
        Zb=np.matmul(B,Rblocks[m])
        BP=np.matmul(B,Pblocks[m])
        Db=np.matmul(BP,B.T)
        geo_s=[B@RLs[m],np.einsum('r,rij->ij',pw,Zb**2)]
        geo_c=[B@PLs[m]@B.T,np.einsum('r,rij->ij',pw,Db**2)]
        for n in range(2,N):
            geo_s.append(lam[n]*Z**(n+1))
            geo_c.append(lam[n]*D**(n+1))
        for n in range(N):
            Ks+=w*bc[n,:,None]*As[n,None,:]*geo_s[n]
            Kc+=w*bc[n,:,None]*bc[n,None,:]*geo_c[n]
        means.append(sd*multi.a0(r))
        caches.append((Z,D,sd,r,bc,dct,dcs,Zb,BP,Db,geo_s,geo_c))
    means=np.array(means);mean=weights@means;centered=means-mean
    Kmean=meanweight*np.einsum('m,mi,mj->ij',weights,centered,centered)
    Kc+=Kmean
    Kc=(Kc+Kc.T)/2
    E=cho_solve(cho_factor(Kc+ridge*np.eye(16),lower=True),Ks)
    V=Vsource@E.T;EY=E@Y
    loss=constant-np.sum(EY*Ks)
    if detail:
        return dict(B=B,t=t,V=V,alpha=B@invU,loss=loss/constant,means=means,mean=mean,
                    mean_penalty=np.sum((V.T@H@V)*Kmean)/constant)
    gKs=-2*EY;gKc=EY@E.T
    dB=np.zeros_like(B);dt=np.zeros(16)
    for m,w in enumerate(weights):
        Z,D,sd,r,bc,dct,dcs,Zb,BP,Db,gs,gc=caches[m]
        gbc=np.zeros_like(bc)
        for n in range(N):
            gbc[n]=w*(np.sum(gKs*As[n,None,:]*gs[n],axis=1)
                       +2*np.sum(gKc*bc[n,None,:]*gc[n],axis=1))
        ds=np.sum(gbc*dcs,axis=0);dt+=np.sum(gbc*dct,axis=0)
        gL_s=w*gKs*bc[0,:,None]*As[0,None,:]
        gL_c=w*gKc*bc[0,:,None]*bc[0,None,:]
        dB+=gL_s@RLs[m].T+2*gL_c@B@PLs[m]
        gQ_s=w*gKs*bc[1,:,None]*As[1,None,:]
        gQ_c=w*gKc*bc[1,:,None]*bc[1,None,:]
        gZb=2*pw[:,None,None]*Zb*gQ_s[None,:,:]
        dB+=np.matmul(gZb,Rblocks[m].transpose(0,2,1)).sum(axis=0)
        gDb=2*pw[:,None,None]*Db*gQ_c[None,:,:]
        BPt=np.matmul(B,Pblocks[m].transpose(0,2,1))
        dB+=np.matmul(gDb,BPt).sum(axis=0)+np.matmul(gDb.transpose(0,2,1),BP).sum(axis=0)
        gZ=np.zeros_like(Z);gD=np.zeros_like(D)
        for n in range(2,N):
            gZ+=w*gKs*bc[n,:,None]*As[n,None,:]*lam[n]*(n+1)*Z**n
            gD+=w*gKc*bc[n,:,None]*bc[n,None,:]*lam[n]*(n+1)*D**n
        gm=2*meanweight*w*(gKc@centered[m])
        ds+=gm*np.exp(-r*r/2)/np.sqrt(2*np.pi)
        dt+=gm*ndtr(r)
        gD[np.diag_indices(16)]+=ds/(2*sd)
        dB+=gZ@Rs[m].T+2*gD@B@Ps[m]
    dX=(dB-B*np.sum(B*dB,axis=1,keepdims=True))/norm
    return loss/constant,np.r_[dX.ravel(),dt]/constant
def initialize(path):
    d=np.load(path)
    B=d['alpha']@U[:,:rank]
    sd=np.linalg.norm(B,axis=1)
    return np.r_[(B/sd[:,None]).ravel(),d['t']/sd]
def run(path,label,maxiter=600):
    x=initialize(path)
    initial=evaluate(x)[0]
    result=minimize(evaluate,x,jac=True,method='L-BFGS-B',
       bounds=[(None,None)]*(16*rank)+[(-1.,1.5)]*16,
       options={'maxiter':maxiter,'ftol':2e-12,'gtol':2e-7,'maxls':30,'maxcor':20})
    d=evaluate(result.x,detail=True)
    np.savez(f'/work/spatial_factor_{label}.npz',x=result.x,**d)
    print(label,'initial',initial,'final',d['loss'],'iterations',result.nit,result.message,flush=True)
    print('thresholds',np.round(d['t'],3),'fc1 norm',np.linalg.norm(d['V']),flush=True)
    return d
'''
Path('/work/factorize_spatial.py').write_text(code)
sys.path.insert(0,'/work')
start=time.time()
import factorize_spatial as f
print('spatial initialization seconds',time.time()-start)
best=min(glob.glob('/work/robust_*.npz'),key=lambda p:float(np.load(p)['loss']))
z=np.load(best)
print('direction energy retained in 48 dimensions',np.sum((z['alpha']@f.U[:,:48])**2,axis=1))
x=f.initialize(best)
value,grad=f.evaluate(x)
rng=np.random.default_rng(4);d=rng.normal(size=x.size);d/=np.linalg.norm(d)
eps=1e-5
fd=(f.evaluate(x+eps*d)[0]-f.evaluate(x-eps*d)[0])/(2*eps)
print('spatial gradient check',fd,grad@d)
f.run(best,'best',600)
f.run('/work/robust_signed_0.npz','signed',600)
print('total seconds',time.time()-start)
