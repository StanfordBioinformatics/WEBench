# WHY: Define a multiscale, weight-only tensor criterion and check its gradients.
code=r'''
import numpy as np
from scipy.special import ndtr
from scipy.linalg import cho_factor, cho_solve
from tensor_compress12 import TensorCompressor

class MultiScaleCompressor(TensorCompressor):
    def __init__(self,degree=12,regularizer=.0003):
        super().__init__(degree=degree,regularizer=regularizer)
        self.scales=np.array([.36,1.,2.56])
        self.probs=np.array([.5*(2.56-1)/(2.56-.36),.5,.5*(1-.36)/(2.56-.36)])
        rho=float(np.load('/work/tensor_geometry.npz')['rho'])
        self.hzero=64/(8+2*sum((8-d)*rho**d for d in range(1,8)))
        smu=self.beta[None,:]/self.gamma[None,:]+self.D
        svar=np.diagonal(self.R[np.arange(8)*9],axis1=1,axis2=2)
        self.sas=[]; self.smeans=[]
        self.Kss=np.zeros((128,128))
        for v,p in zip(self.scales,self.probs):
            sa,_,_,mean=self.coefficients(smu,v*svar)
            self.sas.append(sa); self.smeans.append(mean)
            for m in range(1,self.degree+1):
                self.Kss+=p*self.h[m-1]*v**m/64*np.sum(
                    sa[m,self.y,:,None]*sa[m,self.z,None,:]*self.R**m,axis=0)
        self.smeans=np.array(self.smeans)
        self.source_mean=self.probs@self.smeans
        ds=self.smeans-self.source_mean
        self.Kss+=self.hzero*(ds.T*self.probs)@ds
        self.constant=np.sum(self.outgram*self.Kss)

    def evaluate(self,v,grad=True,details=False):
        X=v[:2048].reshape(16,128)
        lengths=np.sqrt(np.sum(X*X,axis=1,keepdims=True)+1e-24)
        U=X/lengths; t=v[2048:]
        mu=self.Du@U.T+t[None,:]
        PU=U@self.diagpair
        var=np.sum(PU*U[None,:,:],axis=2)
        rst=self.cross@U.T; UP=U@self.pair; rtt=UP@U.T
        cache=[]; cmeans=[]
        Kst=np.zeros((128,16)); Ktt=np.zeros((16,16))
        for idx,(vscale,p) in enumerate(zip(self.scales,self.probs)):
            ca,dm,dv,mean=self.coefficients(mu,vscale*var)
            cache.append((ca,dm,dv)); cmeans.append(mean)
            sa=self.sas[idx]
            for m in range(1,self.degree+1):
                f=p*self.h[m-1]*vscale**m/64
                Kst+=f*np.sum(sa[m,self.y,:,None]*ca[m,self.z,None,:]*rst**m,axis=0)
                Ktt+=f*np.sum(ca[m,self.y,:,None]*ca[m,self.z,None,:]*rtt**m,axis=0)
        cmeans=np.array(cmeans); cmean=self.probs@cmeans
        ds=self.smeans-self.source_mean
        dc=cmeans-cmean
        Kst+=self.hzero*(ds.T*self.probs)@dc
        Ktt+=self.hzero*(dc.T*self.probs)@dc
        Ktt=(Ktt+Ktt.T)/2
        factor=cho_factor(Ktt+self.regularizer*np.eye(16),lower=True,check_finite=False)
        P=cho_solve(factor,Kst.T,check_finite=False).T
        QP=self.outgram@P
        loss=(self.constant-np.sum(Kst*QP))/self.constant
        if details:
            fc=self.sourceout@P; q=U@self.iroot
            cw=(q@(self.A/self.gamma[:,None])).reshape(16,128,7,1)
            cb=q@((self.b-self.beta)/self.gamma)+t
            fb=self.fc1b+self.sourceout@self.source_mean-fc@cmean
            return loss,dict(conv6_w=cw,conv6_b=cb,fc1_w=fc,fc1_b=fb),dict(
                U=U,t=t,q=q,fc=fc,mean=cmean,Kst=Kst,Ktt,
                residual=(self.constant-2*np.sum(Kst*QP)+np.sum((P.T@QP)*Ktt))/self.constant)
        if not grad: return loss
        gst=-2*QP; gtt=P.T@QP
        drst=np.zeros_like(rst); drtt=np.zeros_like(rtt)
        gmu=np.zeros_like(mu); gvar=np.zeros_like(var)
        for idx,(vscale,p) in enumerate(zip(self.scales,self.probs)):
            ca,dm,dv=cache[idx]; sa=self.sas[idx]
            ga=np.zeros_like(ca)
            for m in range(1,self.degree+1):
                f=p*self.h[m-1]*vscale**m/64
                ps=rst**m; pt=rtt**m
                ay=ca[m,self.y]; az=ca[m,self.z]; sy=sa[m,self.y]
                drst+=f*m*gst[None,:,:]*sy[:,:,None]*az[:,None,:]*rst**(m-1)
                drtt+=f*m*gtt[None,:,:]*ay[:,:,None]*az[:,None,:]*rtt**(m-1)
                gz=f*np.einsum('ij,pij,pi->pj',gst,ps,sy,optimize=True)
                gy=f*np.einsum('ij,pij,pj->pi',gtt,pt,az,optimize=True)
                gz+=f*np.einsum('ij,pij,pi->pj',gtt,pt,ay,optimize=True)
                ga[m]=gy.reshape(8,8,16).sum(axis=1)+gz.reshape(8,8,16).sum(axis=0)
            gmu+=np.sum(ga*dm,axis=0)
            gvar+=vscale*np.sum(ga*dv,axis=0)
            gm=self.hzero*p*(ds[idx]@gst+2*dc[idx]@gtt)
            sig=np.sqrt(vscale*var); tt=mu/sig
            phi=np.exp(-.5*tt*tt)/np.sqrt(2*np.pi)
            gmu+=gm[None,:]*ndtr(tt)/8
            gvar+=gm[None,:]*vscale*phi/(16*sig)
        gU=(drst.transpose(0,2,1)@self.cross).sum(axis=0)
        gU+=(drtt@(U@self.pair.transpose(0,2,1))+drtt.transpose(0,2,1)@UP).sum(axis=0)
        gU+=gmu.T@self.Du+np.sum(2*gvar[:,:,None]*PU,axis=0)
        gX=(gU-np.sum(gU*U,axis=1,keepdims=True)*U)/lengths
        gt=gmu.sum(axis=0)
        return loss,np.concatenate([gX.ravel(),gt])/self.constant
'''
open('/work/tensor_multiscale.py','w').write(code)
import sys, numpy as np
sys.path.insert(0,'/work')
from tensor_multiscale import MultiScaleCompressor
M=MultiScaleCompressor()
x=np.load('/work/best_tensor12.npz')['x']
f,g=M.evaluate(x)
print('scale variances, probabilities',M.scales,M.probs,'weighted variance',M.scales@M.probs)
print('multiscale tensor loss at nominal optimum',f,'source tensor energy',M.constant)
rng=np.random.default_rng(27)
for kind in ['all','offsets']:
    d=rng.normal(size=x.shape)
    if kind=='offsets': d[:2048]=0
    d/=np.linalg.norm(d)
    eps=1e-5
    fd=(M.evaluate(x+eps*d,False)-M.evaluate(x-eps*d,False))/(2*eps)
    print('gradient',kind,'analytic',g@d,'finite difference',fd,'error',abs(g@d-fd))
