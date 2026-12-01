# WHY: Align weight-derived class coefficients with color and spectral descriptors of the first-layer kernels.
# The least-squares targets and bases are all derived from weights, not examples or activations.
import numpy as np
from scipy.fft import dctn
w=np.load("/work/weights.npz")
K=w["conv1_w"]; C=K.sum((2,3))
Q=dctn(K,axes=(2,3),norm="ortho")
freq=(np.arange(3)[:,None]/3)**2+(np.arange(5)[None,:]/5)**2
L=Q.sum(1)/np.sqrt(3)
N=[]
for low,high in [(0,.12),(.12,.35),(.35,2)]:
    mask=(freq>=low)&(freq<high); mask[0,0]=False
    N.append(np.sum(L[:,mask]**2,1))
    N.append(np.sum(Q[:,:,mask]**2,(1,2))-N[-1])
N=np.array(N).T
np.set_printoptions(precision=3,suppress=True,linewidth=220)
sets=[("spectral",N),("spectral+bias",np.c_[N,w["conv1_b"]]),
      ("spectral+color_energy",np.c_[N,C**2]),
      ("spectral+color_cov",np.c_[N,*[C[:,i]*C[:,j] for i in range(3) for j in range(i,3)]])]
tr=np.load("/work/conv1_traces.npz")
eq=np.load("/work/equalized_traces.npz")
for name,T0 in [("signed",tr["signed"]),("centered",tr["centered"]),("sv_sqrt",eq["0.5"]),("guided",tr["guided"])]:
    T=T0-T0.mean(0)
    T/=np.linalg.norm(T,axis=1,keepdims=True)
    print("\nTRACE",name)
    for nm,B in sets:
        B=np.c_[np.ones(32),B]
        # Remove the span of the nuisance weight descriptors from both weight matrices.
        P=np.eye(32)-B@np.linalg.pinv(B)
        A=C.T@P@C
        rgb=T@P@C@np.linalg.pinv(A)
        print(nm,"RGB coordinates")
        print(np.round(rgb,3))
