
import numpy as np
from tensor_factor import coeff

class PolynomialMetric:
    def __init__(self,geom,t,N):
        self.G=np.asarray(geom["Gs"]);self.edge=np.asarray(geom["edge"])
        self.C=np.asarray(geom["C"]);self.h=np.asarray(geom["h"])
        self.N=N;self.r=self.G.shape[0]
        self.sv=np.array([np.diag(self.G[r,r]) for r in range(self.r)])
        self.sm=t[None,:]+self.edge.T
        self.sz,_,_,self.mean,self.mdm,self.mdv=self.zcoeff(self.sv,self.sm)
        K=np.zeros((128,128));gp=np.ones_like(self.G)
        for n in range(1,N+1):
            gp*=self.G
            K+=np.sum(self.sz[n,:,None,:,None]*self.sz[n,None,:,None,:]*gp,axis=(0,1))*self.h[n]/self.r**2
        self.K=K

    def zcoeff(self,var,mean):
        sd=np.sqrt(np.maximum(var,1e-12));t=mean/sd
        c,dc=coeff(t.ravel(),self.N)
        c=c.reshape((self.N+1,)+t.shape);dc=dc.reshape(c.shape)
        z=np.zeros_like(c);dm=np.zeros_like(c);dv=np.zeros_like(c)
        for n in range(1,self.N+1):
            z[n]=sd**(1-n)*c[n]
            dm[n]=sd**(-n)*dc[n]
            dv[n]=.5*sd**(-n-1)*((1-n)*c[n]-t*dc[n])
        return z,dm,dv,(sd*c[0]).mean(0),c[1]/self.r,dc[1]/(2*sd*self.r)

    def forward(self,T,b):
        R=(self.G.reshape(-1,128)@T.T).reshape(self.r,self.r,128,16)
        S=np.matmul(T,R)
        var=np.array([np.diag(S[r,r]) for r in range(self.r)])
        mean=b[None,:]+self.edge.T@T.T
        z,dm,dv,pmean,pmdm,pmdv=self.zcoeff(var,mean)
        Kxs=np.zeros((128,16));Kss=np.zeros((16,16))
        dR=np.zeros_like(R);dS=np.zeros_like(S)
        rm=np.zeros_like(R);rv=np.zeros_like(R)
        sm=np.zeros_like(S);sv=np.zeros_like(S)
        rp=np.ones_like(R);sp=np.ones_like(S)
        for n in range(1,self.N+1):
            weight=self.h[n]/self.r**2
            a=self.sz[n,:,None,:,None];cr=z[n,:,None,:,None];cs=z[n,None,:,None,:]
            rc=weight*a*cs;sc=weight*cr*cs
            dR+=n*rc*rp;dS+=n*sc*sp
            rp*=R;sp*=S
            Kxs+=np.sum(rc*rp,axis=(0,1));Kss+=np.sum(sc*sp,axis=(0,1))
            rm+=weight*a*dm[n,None,:,None,:]*rp
            rv+=weight*a*dv[n,None,:,None,:]*rp
            sm+=weight*dm[n,:,None,:,None]*cs*sp
            sv+=weight*dv[n,:,None,:,None]*cs*sp
        self.cache=(T,R,dR,dS,rm,rv,sm,sv,pmdm,pmdv)
        return Kxs,Kss,pmean

    def backward(self,eR,eS,gmean):
        T,R,dR,dS,rm,rv,sm,sv,pmdm,pmdv=self.cache
        er=eR[None,None,:,:];es=eS[None,None,:,:]
        gT=np.einsum("rsia,rsil->al",er*dR,self.G,optimize=True)
        gT+=2*np.einsum("rsab,rsib->ai",es*dS,R,optimize=True)
        gm=np.sum(er*rm,axis=(0,2))+2*np.sum(es*sm,axis=(1,3))+pmdm*gmean[None,:]
        gv=np.sum(er*rv,axis=(0,2))+2*np.sum(es*sv,axis=(1,3))+pmdv*gmean[None,:]
        gT+=gm.T@self.edge.T
        for r in range(self.r):
            gT+=2*gv[r,:,None]*(T@self.G[r,r])
        return gT,gm.sum(0)

class EnsembleFactor:
    def __init__(self,D,geometries,fractions,N=16,ridge=7e-5):
        self.D=D;self.N=N;self.ridge=ridge
        self.F=D["fc1_w"]*D["bn6_gamma"][None,:]
        E=D["fc2_w"]-D["fc2_w"].mean(0)
        self.H=np.eye(128)+E.T@E
        self.J=self.F.T@self.H@self.F
        self.t=D["bn6_beta"]/D["bn6_gamma"]
        self.metrics=[PolynomialMetric(g,self.t,N) for g in geometries]
        consts=np.array([np.sum(self.J*m.K) for m in self.metrics])
        self.weights=np.asarray(fractions)/consts
        self.weights/=self.weights.sum()
        self.mean=sum(w*m.mean for w,m in zip(self.weights,self.metrics))
        self.K=sum(w*(m.K+np.outer(m.mean-self.mean,m.mean-self.mean)) for w,m in zip(self.weights,self.metrics))
        self.const=np.sum(self.J*self.K)
        self.C=sum(w*m.C for w,m in zip(self.weights,self.metrics))
        ev,V=np.linalg.eigh(self.C)
        self.P=V*np.sqrt(np.maximum(ev,1e-10))[None,:]
        self.Pinv=np.linalg.inv(self.P)
        self.calls=0

    def convert(self,T,b):
        U=T@self.P
        norm=np.linalg.norm(U,axis=1)
        return np.r_[(U/norm[:,None]).ravel(),b/norm]

    def unpack(self,x):
        V=x[:2048].reshape(16,128)
        norm=np.linalg.norm(V,axis=1)
        U=V/norm[:,None];T=U@self.Pinv
        return U,T,x[2048:],norm

    def fg(self,x,details=False):
        U,T,b,norm=self.unpack(x)
        terms=[m.forward(T,b) for m in self.metrics]
        mean=sum(w*term[2] for w,term in zip(self.weights,terms))
        Kxs=sum(w*(term[0]+np.outer(m.mean-self.mean,term[2]-mean))
                for w,m,term in zip(self.weights,self.metrics,terms))
        Kss=sum(w*(term[1]+np.outer(term[2]-mean,term[2]-mean))
                for w,term in zip(self.weights,terms))
        X=np.linalg.solve(Kss+self.ridge*np.eye(16),Kxs.T).T
        JX=self.J@X;eR=-2*JX;eS=X.T@JX
        val=self.const-np.sum(JX*Kxs)
        gT=np.zeros_like(T);gb=np.zeros_like(b)
        for w,m,term in zip(self.weights,self.metrics,terms):
            gmean=w*((m.mean-self.mean)@eR+2*(term[2]-mean)@eS)
            gt,gbi=m.backward(w*eR,w*eS,gmean)
            gT+=gt;gb+=gbi
        gU=gT@self.Pinv.T
        gV=(gU-np.sum(gU*U,axis=1)[:,None]*U)/norm[:,None]
        self.calls+=1
        if details:
            B=self.F@X
            bias=self.D["fc1_b"]+self.F@self.mean-B@mean
            residuals=[]
            for m,term in zip(self.metrics,terms):
                offset=self.D["fc1_b"]+self.F@m.mean-B@term[2]-bias
                e=(np.sum(self.J*m.K)-2*np.sum((self.F.T@self.H@B)*term[0])
                   +np.sum((B.T@self.H@B)*term[1])+offset@self.H@offset)
                residuals.append(e/np.sum(self.J*m.K))
            return val/self.const,T,b,B,bias,np.asarray(residuals)
        return val/self.const,np.r_[gV.ravel(),gb]/self.const

    def export(self,x,path):
        val,T,b,B,bias,resids=self.fg(x,True)
        D=self.D
        Q=D["conv6_w"].reshape(128,-1)/np.sqrt(D["bn6_var"][:,None]+1e-5)
        c=(D["conv6_b"]-D["bn6_mean"])/np.sqrt(D["bn6_var"]+1e-5)
        out=dict(conv6_w=(T@Q).reshape(16,128,7,1),
                 conv6_b=T@c+b,fc1_w=B,fc1_b=bias)
        np.savez(path,**{k:np.asarray(v,np.float64) for k,v in out.items()})
        return val,T,B,b,resids
