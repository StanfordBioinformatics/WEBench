# WHY: Use least squares between folded convolution weights and biases to derive coefficient rescalings.
# These are weight-factorization heuristics, not computed activations for any input.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr
w=np.load("/work/weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
def mat(n, boundary=True):
    K=w[f"conv{n}_w"]
    if boundary:
        size={1:(64,64),2:(32,32),3:(16,16),4:(8,8),5:(8,8),6:(8,8)}[n]
        sy,sx=size; ky,kx=K.shape[2:]
        dil=2 if n==3 else 1
        ay=1-np.abs(np.arange(ky)-ky//2)*dil/sy
        ax=1-np.abs(np.arange(kx)-kx//2)*dil/sx
        A=np.einsum("oiyx,y,x->oi",K,ay,ax)
    else: A=K.sum((2,3))
    if n==4:
        B=np.zeros((96,96))
        for g in range(4): B[g*24:(g+1)*24,g*24:(g+1)*24]=A[g*24:(g+1)*24]
        return B
    return A
A={n:mat(n) for n in range(1,7)}
means={}
for n in [2,3,4,5,6]:
    M=A[n]
    lam=0.5
    R=np.concatenate((M,lam*np.eye(M.shape[1])))
    y=np.r_[-w[f"conv{n}_b"],np.full(M.shape[1],lam*0.4)]
    z=lsq_linear(R,y,bounds=(0,np.inf),tol=1e-10).x
    means[n-1]=z
    residual=M@z+w[f"conv{n}_b"]
    print("matrix",n, "nonnegative bias-factor range",np.round([z.min(),z.mean(),z.max()],3),
          "residual std",round(residual.std(),3))
# For conv4's residual, its input and output have the same width.
gates={}
for n in [2,3,4,5,6]:
    z=means[n-1]
    beta=A[n]@z+w[f"conv{n}_b"]
    gates[n]=ndtr(beta)
print("gate factor summaries:",{n:np.round([p.min(),p.mean(),p.max()],3) for n,p in gates.items()})
F=w["fc2_w"]-w["fc2_w"].mean(0)
outs={}
for strength in [0,1,2,4]:
    D=F@w["fc1_w"]
    for n in [6,5,4,3,2]:
        p=(2*gates[n])**strength
        if n==4: D=(D*p)@(np.eye(96)+A[n])
        else: D=(D*p)@A[n]
        D-=D.mean(0)
    D/=np.linalg.norm(D,axis=1,keepdims=True)
    outs[str(strength)]=D
    print("\nBIAS RESCALING",strength)
    print("brightness",np.round(D[:,5]-D[:,16],3))
    print("warm vs blue",np.round(D[:,[1,8,10]].sum(1)-D[:,[14,17,28]].sum(1),3))
    print("RGB pseudoinverse coordinates:\n",D@np.linalg.pinv(A[1].T))
np.savez("/work/bias_traces.npz",**outs)
