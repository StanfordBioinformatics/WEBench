# WHY: Implement a weight-only tensor-factorisation objective and verify its derivatives.
code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize
try:
    from threadpoolctl import threadpool_limits
    threadpool_limits(2)
except ImportError:
    pass

class TensorCompressor:
    def __init__(self, regularizer=0.0003):
        S=np.load('/work/source_weights.npz')
        F=np.load('/work/folded.npz')
        G=np.load('/work/tensor_geometry.npz')
        P=np.load('/work/metric_parts.npz')
        self.A=F['A']; self.b=F['b']; self.B=F['B']
        self.gamma=S['bn6_gamma'].astype(float)
        self.beta=S['bn6_beta'].astype(float)
        self.fc1b=S['fc1_b'].astype(float)
        self.R=G['R']; self.cross=G['cross']; self.pair=G['pair']
        self.root=G['root']; self.iroot=G['iroot']; self.outgram=G['outgram']
        self.sourceout=G['sourceout']; self.h=G['h']; self.regularizer=regularizer
        self.degree=len(self.h); self.k=16; self.d=128
        self.y=np.repeat(np.arange(8),8); self.z=np.tile(np.arange(8),8)
        self.diagpair=self.pair[np.arange(8)*9]
        astd=self.A.reshape(128,128,7)/self.gamma[:,None,None]
        shifts=np.arange(-3,4)
        masks=np.array([((y+shifts>=0)&(y+shifts<8)).astype(float) for y in range(8)])
        D=np.einsum('icr,c,yr->yi',astd,P['mu5'],masks,optimize=True)
        self.D=D-D.mean(axis=0,keepdims=True)
        self.Du=self.D@self.iroot
        source_mu=self.beta[None,:]/self.gamma[None,:]+self.D
        source_var=np.diagonal(self.R[np.arange(8)*9],axis1=1,axis2=2)
        self.sa,_,_,self.source_mean=self.coefficients(source_mu,source_var)
        self.Kss=np.zeros((128,128))
        for m in range(1,self.degree+1):
            self.Kss += self.h[m-1]/64*np.sum(
                self.sa[m,self.y,:,None]*self.sa[m,self.z,None,:]*self.R**m,axis=0)
        self.constant=np.sum(self.outgram*self.Kss)
        self.calls=0

    def coefficients(self,mu,var):
        var=np.maximum(var,1e-10)
        sigma=np.sqrt(var); t=mu/sigma
        phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
        a=np.zeros((self.degree+1,)+mu.shape)
        dm=np.zeros_like(a); dv=np.zeros_like(a)
        for m in range(1,self.degree+1):
            if m==1:
                c=ndtr(t); dc=phi
            else:
                c=(-1)**(m-2)*eval_hermitenorm(m-2,t)*phi/np.sqrt(factorial(m))
                dc=(-1)**(m-1)*eval_hermitenorm(m-1,t)*phi/np.sqrt(factorial(m))
            a[m]=sigma**(1-m)*c
            dm[m]=sigma**(-m)*dc
            dv[m]=.5*sigma**(-m-1)*((1-m)*c-t*dc)
        mean=(sigma*phi+mu*ndtr(t)).mean(axis=0)
        return a,dm,dv,mean

    def evaluate(self,v,grad=True,details=False):
        X=v[:self.k*self.d].reshape(self.k,self.d)
        lengths=np.sqrt(np.sum(X*X,axis=1,keepdims=True)+1e-24)
        U=X/lengths
        t=v[self.k*self.d:]
        mu=self.Du@U.T+t[None,:]
        PU=U@self.diagpair
        var=np.sum(PU*U[None,:,:],axis=2)
        ca,dm,dv,cmean=self.coefficients(mu,var)
        rst=self.cross@U.T
        UP=U@self.pair
        rtt=UP@U.T
        Kst=np.zeros((128,self.k)); Ktt=np.zeros((self.k,self.k))
        for m in range(1,self.degree+1):
            Kst+=self.h[m-1]/64*np.sum(
                self.sa[m,self.y,:,None]*ca[m,self.z,None,:]*rst**m,axis=0)
            Ktt+=self.h[m-1]/64*np.sum(
                ca[m,self.y,:,None]*ca[m,self.z,None,:]*rtt**m,axis=0)
        Ktt=(Ktt+Ktt.T)/2
        factor=cho_factor(Ktt+self.regularizer*np.eye(self.k),lower=True,check_finite=False)
        P=cho_solve(factor,Kst.T,check_finite=False).T
        QP=self.outgram@P
        loss=(self.constant-np.sum(Kst*QP))/self.constant
        if details:
            fc=self.sourceout@P
            q=U@self.iroot
            cw=(q@(self.A/self.gamma[:,None])).reshape(16,128,7,1)
            cb=q@((self.b-self.beta)/self.gamma)+t
            fb=self.fc1b+self.sourceout@self.source_mean-fc@cmean
            return loss,dict(conv6_w=cw,conv6_b=cb,fc1_w=fc,fc1_b=fb),dict(
                U=U,t=t,q=q,fc=fc,mean=cmean,Kst=Kst,Ktt=Ktt,
                residual=(self.constant-2*np.sum(Kst*QP)+np.sum((P.T@QP)*Ktt))/self.constant)
        if not grad:
            return loss
        gst=-2*QP
        gtt=P.T@QP
        drst=np.zeros_like(rst); drtt=np.zeros_like(rtt)
        ga=np.zeros_like(ca)
        for m in range(1,self.degree+1):
            scale=self.h[m-1]/64
            ps=rst**m; pt=rtt**m
            sa=self.sa[m,self.y]
            ay=ca[m,self.y]; az=ca[m,self.z]
            drst+=scale*m*gst[None,:,:]*sa[:,:,None]*az[:,None,:]*rst**(m-1)
            drtt+=scale*m*gtt[None,:,:]*ay[:,:,None]*az[:,None,:]*rtt**(m-1)
            gz=scale*np.einsum('ij,pij,pi->pj',gst,ps,sa,optimize=True)
            gy=scale*np.einsum('ij,pij,pj->pi',gtt,pt,az,optimize=True)
            gz+=scale*np.einsum('ij,pij,pi->pj',gtt,pt,ay,optimize=True)
            ga[m]=gy.reshape(8,8,self.k).sum(axis=1)+gz.reshape(8,8,self.k).sum(axis=0)
        gU=(drst.transpose(0,2,1)@self.cross).sum(axis=0)
        gU+=(drtt@(U@self.pair.transpose(0,2,1))+drtt.transpose(0,2,1)@UP).sum(axis=0)
        gmu=np.sum(ga*dm,axis=0)
        gvar=np.sum(ga*dv,axis=0)
        gU+=gmu.T@self.Du
        gU+=np.sum(2*gvar[:,:,None]*PU,axis=0)
        gt=gmu.sum(axis=0)
        gX=(gU-np.sum(gU*U,axis=1,keepdims=True)*U)/lengths
        gradient=np.concatenate([gX.ravel(),gt])/self.constant
        self.calls+=1
        return loss,gradient

    def initial(self,seed):
        rng=np.random.default_rng(seed)
        E=self.root
        weight=np.sqrt(np.maximum(np.diag(self.outgram),1e-12))
        centers=[rng.choice(128,p=weight/weight.sum())]
        dist=np.full(128,np.inf)
        for j in range(1,self.k):
            dist=np.minimum(dist,np.sum((E-E[centers[-1]])**2,axis=1))
            p=dist*weight
            centers.append(rng.choice(128,p=p/p.sum()))
        cent=E[centers].copy()
        for _ in range(60):
            labels=np.argmin(((E[:,None,:]-cent[None,:,:])**2).sum(axis=2),axis=1)
            new=cent.copy()
            for j in range(self.k):
                ix=labels==j
                if np.any(ix):
                    new[j]=np.average(E[ix],axis=0,weights=weight[ix])
            if np.max(abs(new-cent))<1e-10:
                break
            cent=new
        cent/=np.linalg.norm(cent,axis=1,keepdims=True)
        return np.concatenate([cent.ravel(),np.full(self.k,.35)])

if __name__=='__main__':
    M=TensorCompressor()
    x=M.initial(0)
    f,g=M.evaluate(x)
    rng=np.random.default_rng(18)
    print('initial relative tensor loss',f,'source energy',M.constant)
    for kind in ['all','offsets','directions']:
        d=rng.normal(size=x.shape)
        if kind=='offsets': d[:2048]=0
        if kind=='directions': d[2048:]=0
        d/=np.linalg.norm(d)
        eps=1e-5
        fd=(M.evaluate(x+eps*d,False)-M.evaluate(x-eps*d,False))/(2*eps)
        ag=g@d
        print('gradient check',kind,'analytic',ag,'finite difference',fd,'absolute error',abs(ag-fd))
'''
open('/work/tensor_compress.py','w').write(code)
exec(compile(code,'/work/tensor_compress.py','exec'),{'__name__':'__main__'})
