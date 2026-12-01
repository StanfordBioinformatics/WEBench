# WHY: Include horizontal kernel-overlap products in the pooled weight-tensor objective, without evaluating inputs.
from pathlib import Path
import numpy as np, sys, time
from scipy.optimize import minimize
sys.path.insert(0,"/work")
code=r'''
import numpy as np
from centered_pool_compress import CenteredPoolProblem
from tensor_compress import coeff

class FullPoolProblem(CenteredPoolProblem):
    def __init__(self,dim=64,degree=8,ridge=1e-6,metric_mix=.25):
        super().__init__(dim=dim,degree=degree,ridge=ridge,metric_mix=metric_mix)
        S=np.load("/work/source_weights.npz")
        gamma5=np.abs(S["bn5_gamma"].astype(float))
        ts5=S["bn5_beta"]/gamma5
        aa5,_=coeff(ts5,12)
        K5=S["conv5_w"].astype(float).reshape(128,96,7)
        K5/=np.linalg.norm(K5.reshape(128,-1),axis=1)[:,None,None]
        C5=[]
        for delta in range(-6,7):
            if delta>=0:
                G5=np.einsum("ict,jct->ij",K5[:,:,delta:],K5[:,:,:7-delta],optimize=True)
            else:
                z=-delta
                G5=np.einsum("ict,jct->ij",K5[:,:,:7-z],K5[:,:,z:],optimize=True)
            C5.append(sum(np.outer(gamma5*a,gamma5*a)*(G5**(l+1))
                          for l,a in enumerate(aa5)))
        C5=np.array(C5)
        self.dw=(8-np.abs(np.arange(-6,7)))/64
        A=self.A.reshape(128,128,7)
        E=np.zeros((8,128,128,8))
        for y in range(8):
            for t in range(7):
                r=y+t-3
                if 0<=r<8: E[y,:,:,r]=A[:,:,t]
        T=np.load("/work/spatial_metric.npz")["T"]
        Es=E.reshape(8,128,-1)
        Gs=[]
        for cov in C5:
            Ec=np.einsum("yicr,cd,rs->yids",E,cov,T,optimize=True).reshape(8,128,-1)
            Gs.append(np.einsum("yid,qjd->yqij",Ec,Es,optimize=True))
        Gs=np.array(Gs)
        eta=np.load("/work/padding_weights.npz")["eta"]/self.gamma[None,:]
        norm=np.sqrt(np.mean(np.array([np.diag(Gs[6,y,y]) for y in range(8)]),axis=0)
                     /(1-np.mean(eta**2,axis=0)))
        Gs/=norm[None,None,None,:,None]*norm[None,None,None,None,:]
        basis=self.U.T/self.sv[:,None]
        self.X=np.einsum("ayqij,dj->ayqid",Gs,basis,optimize=True)
        self.M=np.einsum("di,ayqie->ayqde",basis,self.X,optimize=True)
        self.Mdiag=np.array([self.M[6,y,y] for y in range(8)])
        Fq=self.Qh@self.F
        FtF=Fq.T@Fq
        self.constants=np.array([
            np.einsum("a,ij,yi,qj,ayqij->",self.dw,FtF,self.ds[l-1],self.ds[l-1],Gs**l,optimize=True)/64
            for l in range(1,degree+1)])
        self.total=self.constants.sum()
        self.horizontal_metric=C5

    def evaluate(self,x,gradient=True,details=False):
        B,norms,V,t=self.unpack(x)
        H=np.einsum("ayqid,jd->ayqij",self.X,V,optimize=True)
        VMt=np.einsum("kd,ayqed->ayqke",V,self.M,optimize=True)
        R=np.einsum("jd,ayqkd->ayqjk",V,VMt,optimize=True)
        VMdiag=np.einsum("kd,yde->yke",V,self.Mdiag,optimize=True)
        sd=np.sqrt(np.maximum(np.einsum("kd,ykd->yk",V,VMdiag),1e-15))
        localmean=t[None,:]+self.Mu@V.T
        z=localmean/sd
        aa,da=coeff(z,self.degree)
        ds=np.array([sd**(1-l)*aa[l-1] for l in range(1,self.degree+1)])
        J=self.ridge*np.eye(self.k); Z=np.zeros((128,self.k))
        powers=[]
        for l in range(1,self.degree+1):
            Hl=H**l; Rl=R**l; dc=ds[l-1]; P=self.Pp[l-1]
            powers.append((Hl,Rl))
            J+=np.einsum("a,yj,qk,ayqjk->jk",self.dw,dc,dc,Rl,optimize=True)/64
            Z+=np.einsum("a,yoi,ayqij,qj->oj",self.dw,P,Hl,dc,optimize=True)/64
        C=np.linalg.solve(J,Z.T).T
        Q=C.T@C
        E=self.total-2*np.sum(C*Z)+np.sum(Q*J)
        gv=np.zeros_like(V); gt=np.zeros_like(t); errs=[]
        for l in range(1,self.degree+1):
            dc=ds[l-1]; P=self.Pp[l-1]; Hl,Rl=powers[l-1]
            Xc=np.einsum("yoi,oj->yij",P,C,optimize=True)
            cross=np.einsum("a,yij,ayqij,qj->",self.dw,Xc,Hl,dc,optimize=True)/64
            selfterm=np.einsum("a,jk,yj,qk,ayqjk->",self.dw,Q,dc,dc,Rl,optimize=True)/64
            errs.append(self.constants[l-1]-2*cross+selfterm)
            if gradient:
                crossw=Xc[None,:,None,:,:]*dc[None,None,:,None,:]*(H**(l-1))
                crossw*=self.dw[:,None,None,None,None]
                gv-=2*l*np.einsum("ayqij,ayqid->jd",crossw,self.X,optimize=True)/64
                selfw=Q[None,None,None,:,:]*dc[None,:,None,:,None]*dc[None,None,:,None,:]*(R**(l-1))
                selfw*=self.dw[:,None,None,None,None]
                gv+=2*l*np.einsum("ayqjk,ayqkd->jd",selfw,VMt,optimize=True)/64
                gd=-2*np.einsum("a,yij,ayqij->qj",self.dw,Xc,Hl,optimize=True)/64
                gd+=2*np.einsum("a,jk,yj,ayqjk->qk",self.dw,Q,dc,Rl,optimize=True)/64
                glocal=gd*sd**(-l)*da[l-1]
                gt+=np.sum(glocal,axis=0)
                gv+=glocal.T@self.Mu
                gs=gd*sd**(-l)*((1-l)*aa[l-1]-z*da[l-1])
                gv+=np.einsum("yk,ykd->kd",gs/sd,VMdiag,optimize=True)
        if details:
            return E/self.total,np.array(errs),C,V,t,np.linalg.eigvalsh(J)
        gb=(gv-(gv*V).sum(1)[:,None]*V)/norms[:,None]
        return E/self.total,np.r_[gb.ravel(),gt]/self.total
'''
Path("/work/full_pool_compress.py").write_text(code)
exec(code)
start=time.time()
P=FullPoolProblem()
print("full pooled coefficient squared norms",P.constants,"total",P.total)
print("horizontal metric trace ratios",
      np.trace(P.horizontal_metric,axis1=1,axis2=2)/np.trace(P.horizontal_metric[6]))
x=np.load("/work/centered_best.npz")["x"]
val,grad=P.evaluate(x)
rng=np.random.default_rng(6); v=rng.normal(size=x.size); v/=np.linalg.norm(v)
eps=1e-5
print("gradient check",(P.evaluate(x+eps*v)[0]-P.evaluate(x-eps*v)[0])/(2*eps),grad@v,
      "initial objective",val,flush=True)
result=minimize(P.evaluate,x,method="L-BFGS-B",jac=True,
                bounds=[(None,None)]*(12*P.dim)+[(-2.5,6)]*12,
                options={"maxiter":400,"ftol":3e-10,"gtol":3e-7,"maxls":40})
np.savez("/work/full_pool_best.npz",x=result.x,dim=P.dim,degree=P.degree,
         ridge=P.ridge,metric_mix=.25,objective=result.fun)
print("optimization",result.message,"iterations",result.nit,"objective",result.fun)
print("candidate errors",P.candidate(result.x,"/work/full_pool_candidate.npz"))
print("thresholds",result.x[-12:],"elapsed seconds",time.time()-start)
