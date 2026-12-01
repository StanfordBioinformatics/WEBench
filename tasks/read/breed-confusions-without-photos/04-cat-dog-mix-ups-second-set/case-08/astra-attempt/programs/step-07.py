# WHY: Compose spatial weight kernels algebraically and compare class-direction geometry; no forward activations are evaluated.
import numpy as np
from scipy.fft import rfft2, irfft2
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def compose(K,T,stride=1,dilation=1,groups=1):
    if stride>1:
        E=np.zeros((*K.shape[:2],(K.shape[2]-1)*stride+1,(K.shape[3]-1)*stride+1))
        E[:,:,::stride,::stride]=K
        K=E
    if dilation>1:
        E=np.zeros((*T.shape[:2],(T.shape[2]-1)*dilation+1,(T.shape[3]-1)*dilation+1))
        E[:,:,::dilation,::dilation]=T
        T=E
    size=(K.shape[2]+T.shape[2]-1,K.shape[3]+T.shape[3]-1)
    KF=rfft2(K,s=size)
    TF=rfft2(T,s=size)
    out=np.zeros((K.shape[0],T.shape[1]*groups,*KF.shape[2:]),dtype=complex)
    n=T.shape[0]//groups
    for g in range(groups):
        out[:,g*T.shape[1]:(g+1)*T.shape[1]]=np.einsum(
            "uohw,oihw->uihw",KF[:,g*n:(g+1)*n],TF[g*n:(g+1)*n],optimize=True)
    return irfft2(out,s=size)
def report(name,K):
    X=K.reshape(8,-1); X=X-X.mean(0)
    n=np.linalg.norm(X,axis=1)
    print("\n",name,K.shape,"norm",n)
    print(X@X.T/np.outer(n,n))
    D=np.array([X[i]-X[j] for i,j in [(0,4),(6,1),(3,2),(5,7)]])
    d=np.linalg.norm(D,axis=1)
    print("pair differences",D@D.T/np.outer(d,d))
    return X
A=np.array(W["fc2_w"]); A-=A.mean(0)
K=(A@W["fc1_w"])[:,:,None,None]
saved={}
for i in [6,5,4,3,2,1]:
    if i==4:
        R=compose(K,W["conv4_w"],groups=4)
        R[:,:,1:-1,1:-1]+=K
        K=R
    elif i==3:
        # Algebraic average-pool kernel; not an assertion about max-pool switches.
        E=np.zeros((*K.shape[:2],K.shape[2]*2,K.shape[3]*2))
        for dy in range(2):
            for dx in range(2):
                E[:,:,dy::2,dx::2]=K/4
        K=compose(E,W["conv3_w"],dilation=2)
    else:
        K=compose(K,W[f"conv{i}_w"],stride=2 if i in [1,2] else 1)
    report("through conv"+str(i),K)
    saved["conv"+str(i)]=K
np.savez("/work/spatial_weight_products.npz",**saved)
