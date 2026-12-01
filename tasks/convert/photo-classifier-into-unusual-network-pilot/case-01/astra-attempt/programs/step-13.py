# WHY: Compare linear weight operators and derive a pool-fused factorization.
# Convolving weight kernels is allowed weight algebra; no image or activation is evaluated.
import numpy as np
from scipy.signal import convolve2d
from scipy.linalg import orth
S=np.load("/work/source_weights.npz")
A=S["w1"];B=S["w2"];d=S["head"][:,1]-S["head"][:,0]
P4=np.empty((8,3,6,6))
for i in range(8):
    for c in range(3):
        P4[i,c]=convolve2d(A[i,c],np.ones((4,4))/16)

M=P4.transpose(0,2,1,3).reshape(48,18)
imp=np.sqrt(np.sum((B*d[:,None,None,None])**2,axis=(0,2,3)))
imp/=np.sqrt(np.mean(imp**2))
r=np.repeat(imp,6)
Mw=M*r[:,None]
C=np.zeros((18,6))
for c in range(3):
    C[6*c:6*c+6,2*c]=1
    C[6*c:6*c+6,2*c+1]=np.arange(6)-2.5
U=orth(Mw@C)
fixed=U@(U.T@Mw)
u,s,v=np.linalg.svd(Mw-fixed,full_matrices=False)
keep=8-U.shape[1]
Mh=(fixed+(u[:,:keep]*s[:keep])@v[:keep])/r[:,None]
P4hat=Mh.reshape(8,6,3,6).transpose(0,2,1,3)
print("pool-fused rank8 filter error",np.linalg.norm(P4hat-P4)/np.linalg.norm(P4))
print("moment preservation error",np.max(abs((Mh-M)@C)))

def compose(P):
    size=P.shape[-1]+4
    K=np.zeros((12,3,size,size))
    for o in range(12):
        for i in range(8):
            dilated=np.zeros((5,5))
            dilated[::2,::2]=B[o,i]
            for c in range(3):
                K[o,c]+=convolve2d(dilated,P[i,c])
    return K
reference=compose(P4)
fused=compose(P4hat)

old=np.load("/work/conversion_analysis.npz")["Mhat"].reshape(8,4,3,4).transpose(0,2,1,3)
oldkernel=compose(old)
extra_pool=np.zeros((5,5));extra_pool[::4,::4]=.25
old_effective=np.empty((12,3,12,12))
for o in range(12):
    for c in range(3):
        old_effective[o,c]=convolve2d(oldkernel[o,c],extra_pool)
ref12=np.pad(reference,((0,0),(0,0),(1,1),(1,1)))
weight=abs(d)[:,None,None,None]
print("previous composite weighted kernel error",
      np.linalg.norm((old_effective-ref12)*weight)/np.linalg.norm(ref12*weight))
print("pool-fused composite weighted kernel error",
      np.linalg.norm((fused-reference)*weight)/np.linalg.norm(reference*weight))
np.savez("/work/pool_fusion.npz",Mhat=Mh,P4=P4,P4hat=P4hat,
         reference_kernel=reference,approximate_kernel=fused)
