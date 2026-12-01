# WHY: Build weight-derived geometric metrics and a robust tensor-compression objective.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
import sys,shutil
sys.path.insert(0,"/work")
import numpy as np
from scipy.linalg import eigh
from tensor_design import TensorProblem
p=TensorProblem()
shutil.copyfile("/work/greedy_shift.npz","/work/answer.npz")
A=np.load("/work/algebra.npz")
F=A["F"].reshape(128,128,7)
f5=np.asarray(W["conv5_w"],dtype=np.float64).reshape(128,-1)
g5=np.asarray(W["bn5_gamma"],dtype=np.float64)
f5/=np.linalg.norm(f5,axis=1)[:,None]
channel_metric=(np.eye(128)+f5@f5.T)/2
channel_metric*=g5[:,None]*g5[None,:]
L5=np.linalg.cholesky(channel_metric)
Fp=np.einsum("ict,cj->ijt",F,L5).reshape(128,-1)
Rp=Fp/np.linalg.norm(Fp,axis=1)[:,None]
ev,Q=eigh(Rp@Rp.T)
Up=Q*np.sqrt(np.maximum(ev,1e-12))[None,:]
def shifts(U,R):
    basis=np.linalg.solve(U,R).reshape(128,128,7)
    E=[]
    for y in range(8):
        a=np.zeros((128,128,8))
        for tap in range(7):
            pos=y+tap-3
            if 0<=pos<8:a[:,:,pos]=basis[:,:,tap]
        E.append(a.reshape(128,-1))
    return np.stack([E[i]@E[j].T for i in range(8) for j in range(8)])
S0=np.load("/work/pooling_metric.npz")["S"]
Sp=shifts(Up,Rp)
M=np.load("/work/pooling_metric.npz")["M"]
ev,Q=eigh(M)
L=(Q*np.sqrt(ev)[None,:])@Q.T
np.savez("/work/robust_metrics.npz",U0=p.U,U1=Up,S0=S0,S1=Sp,L=L,
         B0=np.eye(128),B1=np.linalg.solve(p.U,Up))
code=r'''
import numpy as np
from scipy.special import ndtr
from scipy.linalg import cho_factor,cho_solve
from tensor_design import TensorProblem
class RobustProblem(TensorProblem):
    def __init__(self,degree=8,metric_weights=(.5,.5),zero_weight=.08,pool_fraction=.5):
        super().__init__(degree=degree)
        a=np.load("/work/robust_metrics.npz")
        self.L=a["L"]
        self.Cw=self.L@self.C
        self.Vs=[self.Cw*self.cs[:,m][None,:] for m in range(self.degree)]
        self.cg=self.Cw@self.gamma
        self.zero_weight=zero_weight
        self.metrics=[]
        self.energy=zero_weight*np.dot(self.cg,self.cg)
        self.metric_weights=np.asarray(metric_weights)
        for r,wr in enumerate(metric_weights):
            U=a["U"+str(r)];B=a["B"+str(r)]
            S=np.concatenate([np.eye(128)[None,:,:],a["S"+str(r)]],axis=0)
            US=U[None,:,:]@S
            GS=US@U.T
            el=0.;ep=0.
            for m,vs in enumerate(self.Vs,1):
                vgram=vs.T@vs
                el+=np.einsum("ij,ij->",vgram,GS[0]**m)
                ep+=np.einsum("ij,ij->",vgram,np.mean(GS[1:]**m,axis=0))
            sw=np.r_[1-pool_fraction,np.full(64,pool_fraction*el/ep/64)]
            em=(1-pool_fraction)*el+pool_fraction*el
            self.energy+=wr*em
            self.metrics.append(dict(U=U,B=B,S=S,US=US,sw=sw,wr=wr))
            print("metric",r,"local energy",el,"pooled energy",ep,"relative pool scale",el/ep)
        self.ridge=1e-7
    def evaluate(self,x,k=28,variable_t=True,fixed_t=-.19694446928104004,
                 gradient=True,details=False):
        d=128
        X=x[:k*d].reshape(k,d)
        xn=np.maximum(np.linalg.norm(X,axis=1),1e-12)
        Z0=X/xn[:,None]
        t=x[k*d:] if variable_t else np.full(k,fixed_t)
        states=[]
        K=np.eye(k)*self.ridge
        Btotal=np.zeros((128,k))
        muavg=np.zeros(k)
        for met in self.metrics:
            Y=Z0@met["B"]
            rho=np.maximum(np.linalg.norm(Y,axis=1),1e-12)
            Z=Y/rho[:,None]
            q=t/rho
            ac,dc=self.coeff(q)
            co=rho[:,None]*ac
            # Matrix products of shifted parameter vectors only.
            ZS=Z[None,:,:]@met["S"]
            GG=ZS@Z.T
            HH=met["US"]@Z.T
            wr=met["wr"];sw=met["sw"]
            powG=np.ones_like(GG);powH=np.ones_like(HH)
            AG=[];AH=[]
            for mi in range(self.degree):
                powG=powG*GG;powH=powH*HH
                g=np.einsum("s,sij->ij",sw,powG,optimize=True)
                h=np.einsum("s,sij->ij",sw,powH,optimize=True)
                AG.append(g);AH.append(h)
                K+=wr*np.outer(co[:,mi],co[:,mi])*g
                Btotal+=wr*(self.Vs[mi]@h)*co[:,mi][None,:]
            K+=wr*self.zero_weight*np.outer(rho,rho)
            Btotal+=wr*self.zero_weight*np.outer(self.cg,rho)
            phi=np.exp(-q*q/2)/np.sqrt(2*np.pi)
            mu=rho*phi+t*ndtr(q)
            muavg+=wr*mu
            states.append((met,Y,rho,Z,q,ac,dc,co,GG,HH,AG,AH,phi,mu))
        # A single fc1 bias must serve all parameter geometries.
        for st in states:
            K+=st[0]["wr"]*np.outer(st[-1]-muavg,st[-1]-muavg)
        K=(K+K.T)/2
        chol=cho_factor(K,lower=True,check_finite=False)
        V=cho_solve(chol,Btotal.T,check_finite=False).T
        loss=self.energy-np.sum(V*Btotal)
        if details:
            return loss,Z0,t,np.linalg.solve(self.L,V),muavg
        if not gradient:return loss/self.energy
        VV=V.T@V
        dZ0=np.zeros_like(Z0);dt=np.zeros(k)
        for st in states:
            met,Y,rho,Z,q,ac,dc,co,GG,HH,AG,AH,phi,mu=st
            wr=met["wr"];sw=met["sw"]
            dZ=np.zeros_like(Z);dco=np.zeros_like(co)
            powG=np.ones_like(GG);powH=np.ones_like(HH)
            for mi in range(self.degree):
                m=mi+1
                cross=self.Vs[mi].T@V
                Eg=sw[:,None,None]*(VV*np.outer(co[:,mi],co[:,mi]))[None,:,:]*powG
                Eh=sw[:,None,None]*(cross*co[:,mi][None,:])[None,:,:]*powH
                dZ+=2*wr*m*(np.sum((Eg@Z)@np.transpose(met["S"],(0,2,1)),axis=0)
                             -np.sum(np.transpose(Eh,(0,2,1))@met["US"],axis=0))
                dco[:,mi]=2*wr*(np.sum(VV*AG[mi]*co[:,mi][None,:],axis=1)
                                   -np.sum(cross*AH[mi],axis=0))
                powG=powG*GG;powH=powH*HH
            drho=np.sum(dco*(ac-q[:,None]*dc),axis=1)
            dt+=np.sum(dco*dc,axis=1)
            drho+=2*wr*self.zero_weight*(VV@rho-self.cg@V)
            dmu=2*wr*(VV@(mu-muavg))
            drho+=dmu*phi
            dt+=dmu*ndtr(q)
            dY=(dZ-Z*np.sum(dZ*Z,axis=1)[:,None])/rho[:,None]+drho[:,None]*Z
            dZ0+=dY@met["B"].T
        dX=(dZ0-Z0*np.sum(dZ0*Z0,axis=1)[:,None])/xn[:,None]
        grad=np.r_[dX.ravel(),dt] if variable_t else dX.ravel()
        return loss/self.energy,grad/self.energy
    def save_candidate(self,path,x,variable_t=True,fixed_t=-.19694446928104004):
        loss,Z,t,V,mu_new=self.evaluate(x,variable_t=variable_t,fixed_t=fixed_t,details=True)
        phi=np.exp(-self.source_t*self.source_t/2)/np.sqrt(2*np.pi)
        mu=self.gamma*phi+self.beta*ndtr(self.source_t)
        bias=self.fc1_b+self.C@mu-V@mu_new
        np.savez(path,conv6_w=np.asarray((Z@self.P).reshape(28,128,7,1),dtype=np.float64),
                 conv6_b=np.asarray(Z@self.p+t,dtype=np.float64),
                 fc1_w=np.asarray(V,dtype=np.float64),fc1_b=np.asarray(bias,dtype=np.float64))
        return loss/self.energy
'''
open("/work/robust_design.py","w").write(code)
print("Saved robust parameter objective. Backup answer written.")
