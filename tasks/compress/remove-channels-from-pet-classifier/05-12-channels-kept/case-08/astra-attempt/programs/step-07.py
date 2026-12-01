# WHY: Define a data-free tensor-factorization objective and verify its algebraic gradient.
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.linalg import eigh
from pathlib import Path
D=np.load('/work/inspection.npz')
A,b,F=D['A'],D['b'],D['F']
R0=np.load('/work/metrics.npz')['euclidean']
R1=np.load('/work/spatial_metric.npz')['R']
RF=F.T@F
RF/=np.sqrt(np.outer(np.diag(RF),np.diag(RF)))
mask=~np.eye(128,dtype=bool)
def corr(t):
    R=(1-t)*R0+t*R1
    return np.corrcoef(R[mask],RF[mask])[0,1]
r=minimize_scalar(lambda t:-corr(t),bounds=(0,1),method='bounded')
mix=float(r.x)
R=(1-mix)*R0+mix*R1
ev,E=eigh(R)
X=E*np.sqrt(np.maximum(ev,1e-12))
C=np.asarray(W['fc2_w'])
C=C-C.mean(axis=0,keepdims=True)
H0=C.T@C
H=(H0+np.diag(np.diag(H0)))/(2*np.mean(np.diag(H0)))
# A small isotropic term keeps every fc1 direction represented.
H=.9*H+.1*np.eye(128)
np.savez('/work/factor_data.npz',A=A,b=b,F=F,R=R,X=X,H=H,
         gamma=W['bn6_gamma'],beta=W['bn6_beta'],fc1_b=W['fc1_b'])
print("metric blend",mix,"weight-Gram correlation",corr(mix))

code = r'''
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.linalg import solve
D=np.load('/work/factor_data.npz')
X,R,H=D['X'],D['R'],D['H']
F,gamma,beta=D['F'],D['gamma'],D['beta']
V=F*gamma[None,:]
alpha=beta/gamma

def coefficients(t,order):
    t=np.asarray(t)
    phi=np.exp(-.5*t*t)/np.sqrt(2*np.pi)
    cs=[ndtr(t)]
    ds=[phi]
    for n in range(2,order+1):
        scale=np.sqrt(factorial(n))
        cs.append(phi*eval_hermitenorm(n-2,-t)/scale)
        ds.append(phi*eval_hermitenorm(n-1,-t)/scale)
    return np.asarray(cs),np.asarray(ds)

class Factor:
    def __init__(self,order=8,ridge=1e-4):
        self.order=order
        self.ridge=ridge
        self.cs,_=coefficients(alpha,order)
        self.HV=H@V
        G=V.T@self.HV
        self.const=0.
        self.parts=[]
        for n,c in enumerate(self.cs,1):
            q=np.sum(G*np.outer(c,c)*(R**n))
            self.const+=q
            self.parts.append(q)
        self.calls=0
    def calc(self,z,gradient=True,details=False):
        raw=z[:12*128].reshape(12,128)
        lengths=np.linalg.norm(raw,axis=1)
        B=raw/lengths[:,None]
        theta=z[12*128:]
        ct,dt=coefficients(theta,self.order)
        P=X@B.T
        S=B@B.T
        Kxy=np.zeros_like(P)
        Kbb=self.ridge*np.eye(12)
        dP=np.zeros_like(P)
        dS=np.zeros_like(S)
        dtx=np.zeros_like(P)
        dtb=np.zeros_like(S)
        for n,(cs,ctn,dtn) in enumerate(zip(self.cs,ct,dt),1):
            xy=np.outer(cs,ctn)
            bb=np.outer(ctn,ctn)
            Kxy+=xy*P**n
            Kbb+=bb*S**n
            dP+=n*xy*P**(n-1)
            dS+=n*bb*S**(n-1)
            dtx+=np.outer(cs,dtn)*P**n
            dtb+=np.outer(dtn,ctn)*S**n
        cross=V@Kxy
        Q=solve(Kbb,cross.T,assume_a='pos').T
        HQ=H@Q
        loss=self.const-np.sum(Q*(H@cross))
        if details:
            errors=[]
            for n,(cs,ctn) in enumerate(zip(self.cs,ct),1):
                kxy=np.outer(cs,ctn)*P**n
                kbb=np.outer(ctn,ctn)*S**n
                errors.append(self.parts[n-1]-2*np.sum((V.T@HQ)*kxy)
                              +np.sum((Q.T@HQ)*kbb))
            return dict(B=B,theta=theta,Q=Q,loss=loss,errors=np.array(errors),
                        ridge_loss=self.ridge*np.sum(Q*HQ))
        if not gradient:
            return loss
        T=V.T@HQ
        Z=Q.T@HQ
        gB=-2*(T*dP).T@X+2*(Z*dS)@B
        graw=(gB-B*np.sum(gB*B,axis=1,keepdims=True))/lengths[:,None]
        gt=-2*np.sum(T*dtx,axis=0)+2*np.sum(Z*dtb,axis=1)
        self.calls+=1
        return loss,np.r_[graw.ravel(),gt]
'''
Path('/work/factorize.py').write_text(code)
import sys
sys.path.insert(0,'/work')
from factorize import Factor
from scipy.cluster.vq import kmeans2
Z=np.c_[X,F.T/np.linalg.norm(F.T,axis=1,keepdims=True)]/np.sqrt(2)
centers,lab=kmeans2(Z,12,iter=80,minit='++',seed=17)
B=np.stack([X[lab==j].mean(axis=0) for j in range(12)])
B/=np.linalg.norm(B,axis=1,keepdims=True)
z=np.r_[B.ravel(),np.full(12,.4)]
obj=Factor()
loss,grad=obj.calc(z)
rng=np.random.default_rng(7)
for idx in list(rng.choice(1536,6,replace=False))+[1536,1541,1547]:
    dz=np.zeros_like(z);dz[idx]=1e-5
    fd=(obj.calc(z+dz,False)-obj.calc(z-dz,False))/(2e-5)
    print("gradient",idx,"analytic",grad[idx],"finite difference",fd,"error",abs(fd-grad[idx]))
print("source tensor squared norms",obj.parts)
print("initial factorization loss",loss,"relative",loss/obj.const)
np.save('/work/factor_initial.npy',z)
