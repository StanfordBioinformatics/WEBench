# WHY: Fit a positive-semidefinite kernel metric to algebraic relations among source weights and biases only.
import numpy as np
from scipy.optimize import lsq_linear
from pathlib import Path
exec(Path("/work/build_designs.py").read_text())
g=dict(np.load("/work/geometry.npz"))
w=Z["conv1_w"].reshape(32,3,15)
m=g["m1"]; b=Z["conv1_b"]
D=w.sum(2)
colors=np.array([[1,1,1],[1,-1,0],[1,1,-2]],float)
colors/=np.linalg.norm(colors,axis=1,keepdims=True)
ells=np.array([.5,1,2,4,8,16,32,128.])
pos=positions(3,5)
columns=[]; modes=[]
for ci,c in enumerate(colors):
    a=np.einsum("ock,c->ok",w,c)
    for ell in ells:
        K=spatial(pos,ell=float(ell))
        columns.append(np.einsum("ok,kl,ol->o",a,K,a))
        modes.append((ci,ell))
A=np.stack(columns,1)
# Inverting the stated smooth-rectifier formula produces this linear
# relation among variance-metric coefficients, DC directions and bias tensors.
Am=2*np.pi*m[:,None]*D
target=2*np.pi*m*(m-b)
design=np.c_[A,Am]
prior=np.zeros(len(modes)+3)
prior[4]=3
prior[8+4]=.06
prior[16+4]=.06
prior[-3:]=[-.1,-.15,-.2]
regscale=np.r_[np.full(8,1.),np.full(16,.15),np.full(3,.3)]
row_scale=np.maximum(2*np.pi*m*m,.35)
reg=.12
aa=np.vstack([design/row_scale[:,None],reg*np.diag(1/regscale)])
bb=np.r_[target/row_scale,reg*prior/regscale]
lo=np.r_[np.zeros(len(modes)),np.full(3,-.6)]
hi=np.r_[np.full(len(modes),6.),np.full(3,.6)]
fit=lsq_linear(aa,bb,bounds=(lo,hi),tol=1e-11,max_iter=1000).x
coef=fit[:-3].reshape(3,len(ells)); mean=fit[-3:]
rgbcov=sum(coef[i].sum()*np.outer(colors[i],colors[i]) for i in range(3))
print("Color-mode spatial coefficients:\n",np.round(coef,5))
print("Algebraic mean-direction coefficients",np.round(mean,4))
print("Implied pixel covariance\n",np.round(rgbcov,4))
print("Normalized tensor residual",np.linalg.norm((design@fit-target)/row_scale)/np.sqrt(32))
print("Luminance/opponent filter norms",
      np.round(np.linalg.norm(np.einsum("ock,dc->odk",w,colors),axis=2),3))
np.savez("/work/fitted_weight_metric.npz",colors=colors,ells=ells,coef=coef,mean=mean,
         normalized_residual=np.array(np.linalg.norm((design@fit-target)/row_scale)/np.sqrt(32)))
