# WHY: Analyze folded-bias/weight alignment and bias-weighted connection products, using supplied tensors only.
import numpy as np
from scipy.optimize import lsq_linear
np.set_printoptions(precision=3,suppress=True,linewidth=200)
A={}
for i in (1,2,3,5,6):
    A[i]=np.asarray(W[f"conv{i}_w"]).sum((2,3))
A[4]=np.zeros((96,96))
v=np.asarray(W["conv4_w"]).sum((2,3))
for g in range(4):
    A[4][24*g:24*(g+1),24*g:24*(g+1)]=v[24*g:24*(g+1)]
m=np.linalg.lstsq(np.column_stack([A[1],np.ones(32)]),-W["conv1_b"],rcond=None)[0]
print("conv1 bias fit: RGB coefficients and intercept:",m)
print("conv1 bias fit residual RMS:",np.sqrt(np.mean((np.column_stack([A[1],np.ones(32)])@m+W["conv1_b"])**2)))
for i in (2,3,4,5,6):
    T=A[i]; b=np.asarray(W[f"conv{i}_b"])
    lam=.03*np.linalg.norm(T,2)**2
    fit=lsq_linear(np.vstack([T,np.sqrt(lam)*np.eye(T.shape[1])]),
                   np.r_[-b,np.zeros(T.shape[1])],bounds=(0,np.inf)).x
    print("layer",i,"bias-weight alignment residual RMS",np.sqrt(np.mean((T@fit+b)**2)),
          "coefficient min/median/max",np.min(fit),np.median(fit),np.max(fit))
    if i==2:
        print("conv1-channel coefficients",fit)
F=np.asarray(W["fc2_w"]); F-=F.mean(axis=0) if F.flags.writeable else 0
# Make an independent copy to keep all supplied arrays untouched.
F=np.array(W["fc2_w"],copy=True); F-=F.mean(axis=0)
H=np.asarray(W["fc1_w"])
K=np.asarray(W["conv1_w"]); dc=K.sum((2,3))
lum=dc.sum(axis=1)/np.sqrt(3)
tex=np.linalg.norm((K-K.mean((2,3),keepdims=True)).reshape(32,-1),axis=1)
desc=np.column_stack([lum,dc[:,0]-dc[:,2],np.maximum(lum,0),np.maximum(-lum,0),tex])
for strength in (.25,.5,1,2):
    def diag(i):
        b=np.asarray(W[f"conv{i}_b"])
        return .5*(1+np.tanh(strength*b/max(b.std(),1e-9)))
    P=F@H
    P=P*diag(6)
    P=P@A[6]
    P=P*diag(5)
    P=P@A[5]
    P=P*diag(4)
    P=P@(np.eye(96)+.5*A[4])
    P=P*diag(3)
    P=P@A[3]
    P=P*diag(2)
    P=P@A[2]
    P=P*diag(1)
    D=P@desc
    D/=np.maximum(D.std(axis=0),1e-12)
    print("bias weighting",strength,"columns luminosity, red-blue, bright, dark, texture:\n",D)
