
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
