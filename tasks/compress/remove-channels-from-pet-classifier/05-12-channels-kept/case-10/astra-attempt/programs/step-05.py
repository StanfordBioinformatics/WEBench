# WHY: Factor pooled algebraic coefficient tensors, including padding and a layer-5-derived weight metric.
from pathlib import Path
import sys, numpy as np
sys.path.insert(0,"/work")
from tensor_compress import TensorProblem, coeff
from scipy.optimize import minimize

code=r'''
import numpy as np
from tensor_compress import TensorProblem, coeff
from scipy.special import ndtr

class PoolProblem(TensorProblem):
    def __init__(self,dim=48,degree=8,ridge=1e-5,metric_mix=.25):
        super().__init__(dim=dim,degree=degree,ridge=ridge,metric_mix=metric_mix)
        M=np.load("/work/weight_metrics.npz")
        A=self.A.reshape(128,128,7)
        K=np.einsum("ict,cd->idt",A,M["C5h"])
        E=np.zeros((8,128,128,8))
        for y in range(8):
            for t in range(7):
                r=y+t-3
                if 0<=r<8: E[y,:,:,r]=K[:,:,t]
        E=E.reshape(8,128,-1)
        norm=np.sqrt(np.mean(np.sum(E*E,axis=2),axis=0))
        E=E/norm[None,:,None]
        G=np.einsum("yid,qjd->yqij",E,E,optimize=True)
        Gbar=sum(G[y,y] for y in range(8))/8
        ev,U=np.linalg.eigh(Gbar)
        self.sv=np.sqrt(ev[-dim:][::-1])
        self.U=U[:,-dim:][:,::-1]
        self.N=self.U*self.sv
        self.G=Gbar
        basis=self.U.T/self.sv[:,None]
        self.X=np.einsum("yqij,dj->yqid",G,basis,optimize=True)
        self.M=np.einsum("di,yqie->yqde",basis,self.X,optimize=True)
        self.Mdiag=np.array([self.M[y,y] for y in range(8)])
        self.Sstd=np.sqrt(np.array([np.diag(G[y,y]) for y in range(8)]))
        ts=self.beta/self.gamma
        aa,_=coeff(ts[None,:]/self.Sstd,degree)
        self.ds=np.array([self.gamma[None,:]*self.Sstd**(1-l)*aa[l-1]
                          for l in range(1,degree+1)])
        Fq=self.Qh@self.F
        self.Pp=Fq[None,None,:,:]*self.ds[:,:,None,:]
        FtF=Fq.T@Fq
        self.constants=np.array([
            np.einsum("ij,yi,qj,yqij->",FtF,self.ds[l-1],self.ds[l-1],G**l,optimize=True)/64
            for l in range(1,degree+1)])
        self.total=self.constants.sum()
        self.source_mean=self.gamma*np.mean(
            self.Sstd*np.exp(-(ts[None,:]/self.Sstd)**2/2)/np.sqrt(2*np.pi)
            +ts[None,:]*ndtr(ts[None,:]/self.Sstd),axis=0)

    def evaluate(self,x,gradient=True,details=False):
        B,norms,V,t=self.unpack(x)
        H=np.einsum("yqid,jd->yqij",self.X,V,optimize=True)
        VMt=np.einsum("kd,yqed->yqke",V,self.M,optimize=True)
        R=np.einsum("jd,yqkd->yqjk",V,VMt,optimize=True)
        VMdiag=np.einsum("kd,yde->yke",V,self.Mdiag,optimize=True)
        sd=np.sqrt(np.maximum(np.einsum("kd,ykd->yk",V,VMdiag),1e-15))
        z=t[None,:]/sd
        aa,da=coeff(z,self.degree)
        ds=np.array([sd**(1-l)*aa[l-1] for l in range(1,self.degree+1)])
        J=self.ridge*np.eye(self.k); Z=np.zeros((128,self.k))
        powers=[]
        for l in range(1,self.degree+1):
            Hl=H**l; Rl=R**l; dc=ds[l-1]; P=self.Pp[l-1]
            powers.append((Hl,Rl))
            J+=np.einsum("yj,qk,yqjk->jk",dc,dc,Rl,optimize=True)/64
            Z+=np.einsum("yoi,yqij,qj->oj",P,Hl,dc,optimize=True)/64
        C=np.linalg.solve(J,Z.T).T
        Q=C.T@C
        E=self.total-2*np.sum(C*Z)+np.sum(Q*J)
        gv=np.zeros_like(V); gt=np.zeros_like(t); errs=[]
        for l in range(1,self.degree+1):
            dc=ds[l-1]; P=self.Pp[l-1]; Hl,Rl=powers[l-1]
            Xc=np.einsum("yoi,oj->yij",P,C,optimize=True)
            cross=np.einsum("yij,yqij,qj->",Xc,Hl,dc,optimize=True)/64
            selfterm=np.einsum("jk,yj,qk,yqjk->",Q,dc,dc,Rl,optimize=True)/64
            errs.append(self.constants[l-1]-2*cross+selfterm)
            if gradient:
                crossw=Xc[:,None,:,:]*dc[None,:,None,:]*(H**(l-1))
                gv-=2*l*np.einsum("yqij,yqid->jd",crossw,self.X,optimize=True)/64
                selfw=Q[None,None,:,:]*dc[:,None,:,None]*dc[None,:,None,:]*(R**(l-1))
                gv+=2*l*np.einsum("yqjk,yqkd->jd",selfw,VMt,optimize=True)/64
                gd=-2*np.einsum("yij,yqij->qj",Xc,Hl,optimize=True)/64
                gd+=2*np.einsum("jk,yj,yqjk->qk",Q,dc,Rl,optimize=True)/64
                gt+=np.sum(gd*sd**(-l)*da[l-1],axis=0)
                gs=gd*sd**(-l)*((1-l)*aa[l-1]-z*da[l-1])
                gv+=np.einsum("yk,ykd->kd",gs/sd,VMdiag,optimize=True)
        if details:
            return E/self.total,np.array(errs),C,V,t,np.linalg.eigvalsh(J)
        gb=(gv-(gv*V).sum(1)[:,None]*V)/norms[:,None]
        return E/self.total,np.r_[gb.ravel(),gt]/self.total

    def candidate(self,x,path):
        err,errs,Cq,V,t,ev=self.evaluate(x,details=True)
        C=self.Qhi@Cq
        L=(V/self.sv[None,:])@self.U.T
        B=(L/self.gamma[None,:])@self.A
        bias=(L/self.gamma[None,:])@(self.b-self.beta)+t
        sd=np.sqrt(np.einsum("jd,yde,je->yj",V,self.Mdiag,V,optimize=True))
        mu=np.mean(sd*np.exp(-(t[None,:]/sd)**2/2)/np.sqrt(2*np.pi)
                   +t[None,:]*ndtr(t[None,:]/sd),axis=0)
        fb=self.f+self.F@self.source_mean-C@mu
        np.savez(path,conv6_w=B.reshape(12,128,7,1).astype(np.float64),
                 conv6_b=bias.astype(np.float64),fc1_w=C.astype(np.float64),
                 fc1_b=fb.astype(np.float64))
        return err,errs,ev
'''
Path("/work/pool_compress.py").write_text(code)
exec(code)
P=PoolProblem()
print("pooled coefficient squared norms:",P.constants,"total",P.total)
print("local weight norm range",P.Sstd.min(),P.Sstd.max())
x=P.init(9)
val,grad=P.evaluate(x)
rng=np.random.default_rng(42); v=rng.normal(size=x.size); v/=np.linalg.norm(v)
eps=1e-5
fd=(P.evaluate(x+eps*v)[0]-P.evaluate(x-eps*v)[0])/(2*eps)
print("gradient check",fd,np.dot(grad,v),"initial objective",val)
result=minimize(P.evaluate,x,method="L-BFGS-B",jac=True,
                bounds=[(None,None)]*(12*P.dim)+[(-2.5,6)]*12,
                options={"maxiter":800,"ftol":2e-10,"gtol":2e-7,"maxls":40})
print("optimization",result.success,result.message,result.nit,result.fun)
np.savez("/work/pool_run0.npz",x=result.x,dim=P.dim,degree=P.degree,ridge=P.ridge,metric_mix=.25)
print("candidate",P.candidate(result.x,"/work/pool0.npz"))
print("thresholds",result.x[-12:])
