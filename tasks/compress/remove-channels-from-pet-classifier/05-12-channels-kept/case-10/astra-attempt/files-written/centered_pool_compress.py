
import numpy as np
from tensor_compress import TensorProblem, coeff
from scipy.special import ndtr

class CenteredPoolProblem(TensorProblem):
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
        eta=np.load("/work/padding_weights.npz")["eta"]/self.gamma[None,:]
        T=np.load("/work/spatial_metric.npz")["T"]
        te,tu=np.linalg.eigh(T)
        Th=(tu*np.sqrt(te))@tu.T
        E=np.einsum("yicr,rs->yics",E,Th,optimize=True).reshape(8,128,-1)
        random_fraction=1-np.mean(eta**2,axis=0)
        norm=np.sqrt(np.mean(np.sum(E*E,axis=2),axis=0)/random_fraction)
        E=E/norm[None,:,None]
        G=np.einsum("yid,qjd->yqij",E,E,optimize=True)
        Gbar=sum(G[y,y] for y in range(8))/8+eta.T@eta/8
        ev,U=np.linalg.eigh(Gbar)
        self.sv=np.sqrt(ev[-dim:][::-1])
        self.U=U[:,-dim:][:,::-1]
        self.N=self.U*self.sv
        self.G=Gbar
        basis=self.U.T/self.sv[:,None]
        self.Mu=eta@basis.T
        self.X=np.einsum("yqij,dj->yqid",G,basis,optimize=True)
        self.M=np.einsum("di,yqie->yqde",basis,self.X,optimize=True)
        self.Mdiag=np.array([self.M[y,y] for y in range(8)])
        self.Sstd=np.sqrt(np.array([np.diag(G[y,y]) for y in range(8)]))
        ts=self.beta[None,:]/self.gamma[None,:]+eta
        aa,_=coeff(ts/self.Sstd,degree)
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
            self.Sstd*np.exp(-(ts/self.Sstd)**2/2)/np.sqrt(2*np.pi)
            +ts*ndtr(ts/self.Sstd),axis=0)

    def evaluate(self,x,gradient=True,details=False):
        B,norms,V,t=self.unpack(x)
        H=np.einsum("yqid,jd->yqij",self.X,V,optimize=True)
        VMt=np.einsum("kd,yqed->yqke",V,self.M,optimize=True)
        R=np.einsum("jd,yqkd->yqjk",V,VMt,optimize=True)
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
                glocal=gd*sd**(-l)*da[l-1]
                gt+=np.sum(glocal,axis=0)
                gv+=glocal.T@self.Mu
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
        localmean=t[None,:]+self.Mu@V.T
        mu=np.mean(sd*np.exp(-(localmean/sd)**2/2)/np.sqrt(2*np.pi)
                   +localmean*ndtr(localmean/sd),axis=0)
        fb=self.f+self.F@self.source_mean-C@mu
        np.savez(path,conv6_w=B.reshape(12,128,7,1).astype(np.float64),
                 conv6_b=bias.astype(np.float64),fc1_w=C.astype(np.float64),
                 fc1_b=fb.astype(np.float64))
        return err,errs,ev
