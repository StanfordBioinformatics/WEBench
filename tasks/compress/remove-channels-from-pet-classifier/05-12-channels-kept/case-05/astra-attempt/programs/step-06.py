# WHY: Build a weight-only pooled-tensor factorization objective and verify its analytic gradient.
import os
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["OMP_NUM_THREADS"]="2"
import numpy as np
D=np.load("/work/folded.npz")
F=D["K"].reshape(128,128,7)
A=D["A"]
G5=np.load("/work/metrics.npz")["G5"]
M=.5*np.eye(128)+.5*G5/(np.trace(G5)/128)
ev,V=np.linalg.eigh(M)
Ms=(V*np.sqrt(ev))@V.T
# A matrix for each vertical output position; this is a rearrangement of weights only.
L=np.zeros((8,128,128,8))
for p in range(8):
    for r in range(7):
        t=p+r-3
        if 0<=t<8:
            L[p,:,:,t]=F[:,:,r]@Ms
L=L.reshape(8,128,-1)
Gs=np.empty((8,8,128,128))
for p in range(8):
    for q in range(8):
        Gs[p,q]=L[p]@L[q].T
Gavg=sum(Gs[p,p] for p in range(8))/8
gamma=np.asarray(W["bn6_gamma"])
metric_scale=np.median(gamma**2/np.diag(Gavg))
Gs*=metric_scale
Gavg*=metric_scale
ev,V=np.linalg.eigh(Gavg)
print("metric eigenvalue range",ev[0],ev[-1])
H=(V/np.sqrt(ev)[None,:]).T
X=V*np.sqrt(ev)[None,:]
norm=np.linalg.norm(X,axis=1)
U=X/norm[:,None]
E=np.array([H@g@H.T for g in Gs.reshape(64,128,128)])
HE=np.einsum("ij,tjk->tik",U,E)
C=np.einsum("tij,kj->tik",HE,U)
powers=np.array([1,2,3,4])
coeff=np.array([1.,.42,.005,.033])
Kss=sum(c*np.mean(C**int(p),axis=0) for p,c in zip(powers,coeff))
outscale=np.sqrt(.5+.5*np.sum(D["B"]**2,axis=0)/np.mean(np.sum(D["B"]**2,axis=0)))
Target=(outscale[:,None]*A)*norm[None,:]
const=float(np.sum((Target.T@Target)*Kss))
np.savez("/work/tensor_problem.npz",E=E,HE=HE,U=U,Target=Target,
         const=const,powers=powers,coeff=coeff,H=H,norm=norm,
         outscale=outscale,metric_scale=metric_scale)
code=r'''
import numpy as np
from scipy.linalg import cho_factor, cho_solve
class Problem:
    def __init__(self,path="/work/tensor_problem.npz"):
        d=np.load(path)
        for k in d.files: setattr(self,k,d[k])
        self.const=float(self.const)
    def calc(self,z,detail=False):
        Z=z.reshape(12,128)
        zn=np.linalg.norm(Z,axis=1,keepdims=True)
        R=Z/zn
        SC=self.HE@R.T
        RE=np.matmul(R,self.E)
        CC=np.matmul(RE,R.T)
        Ksc=np.zeros((128,12));Kcc=np.zeros((12,12))
        dsc=np.zeros_like(SC);dcc=np.zeros_like(CC)
        for p,c in zip(self.powers,self.coeff):
            p=int(p)
            Ksc+=c*np.mean(SC**p,axis=0)
            Kcc+=c*np.mean(CC**p,axis=0)
            dsc+=c*p*SC**(p-1)
            dcc+=c*p*CC**(p-1)
        Kcc=(Kcc+Kcc.T)*.5
        ridge=1e-8
        Kreg=Kcc+ridge*np.eye(12)
        D=self.Target@Ksc
        P=cho_solve(cho_factor(Kreg,lower=True,check_finite=False),D.T,check_finite=False).T
        loss=(self.const-np.sum(P*D))/self.const
        cross=self.Target.T@P
        gram=P.T@P
        g=-2*np.mean(np.matmul((cross[None,:,:]*dsc).transpose(0,2,1),self.HE),axis=0)
        # E[p,q].T = E[q,p]; sum covers both orientations.
        RET=np.matmul(R,self.E.transpose(0,2,1))
        g+=2*np.mean(np.matmul(gram[None,:,:]*dcc,RET),axis=0)
        g=(g-R*np.sum(g*R,axis=1,keepdims=True))/zn/self.const
        if detail: return loss,R,P/self.outscale[:,None],Kcc
        return loss,g.ravel()
'''
open("/work/tensor_opt.py","w").write(code)
import sys
sys.path.insert(0,"/work")
from tensor_opt import Problem
prob=Problem()
rng=np.random.default_rng(177)
Z=U[rng.choice(128,12,replace=False)].copy()
loss,grad=prob.calc(Z.ravel())
v=rng.normal(size=Z.size);v/=np.linalg.norm(v)
ep=1e-5
fd=(prob.calc(Z.ravel()+ep*v)[0]-prob.calc(Z.ravel()-ep*v)[0])/(2*ep)
print("weight-tensor target norm",const)
print("initial relative tensor error",loss)
print("gradient analytic/numerical",grad@v,fd)
print("source metric norms",np.quantile(norm,[0,.1,.5,.9,1]))
