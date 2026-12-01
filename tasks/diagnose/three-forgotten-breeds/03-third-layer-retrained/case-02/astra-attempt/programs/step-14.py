# WHY: Compute class-aligned filter energies and weight-derived covariance quadratic forms, not activations.
import numpy as np
from scipy.fft import dctn
w=np.load("/work/weights_copy.npz"); ds=np.load("/work/balance_directions.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=200)
C=w["conv3_w"]; c=C.reshape(96,-1); b=w["conv3_b"]; sums=c.sum(1)
Cfreq=dctn(C,axes=(2,3),norm="ortho")
c2=w["conv2_w"].reshape(64,-1)
R=c2@c2.T
R=R/np.sqrt(np.outer(np.diag(R),np.diag(R)))
rho=np.clip(R,-1,1)
K=(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1)/(np.pi-1)
# Quadratic-form norms under several PSD channel/position coefficient kernels.
norms={"iid":np.linalg.norm(c,axis=1)}
for alpha in [0,.25,.5,.75,1.]:
    spatial=(1-alpha)*np.eye(9)+alpha*np.ones((9,9))
    for key,kernel in [("filter_cosine",R),("positive_kernel",K)]:
        KK=np.kron(kernel,spatial)
        norms[f"{key}_sp{alpha}"]=np.sqrt(np.maximum(np.einsum("ij,jk,ik->i",c,KK,c),1e-15))
for key in ["linear_r0.5","linear_r1.0","posF1_r0.5"]:
    d=ds[key]
    print("\nCLASS DIRECTION",key)
    pc=np.einsum("jo,oihw->jihw",d,Cfreq)
    allnorm=np.linalg.norm(pc.reshape(16,-1),axis=1)
    dc=np.linalg.norm(pc[:,:,0,0],axis=1)
    hi=np.sqrt(np.maximum(allnorm**2-dc**2,0))
    print("all, DC, high, DC/high:")
    print(np.stack([allnorm,dc,hi,dc/hi],axis=1))
    for name,n in norms.items():
        # Centering removes the component common to all conv3 channels.
        q=b+.30*sums
        k=-q.mean()/n.mean()
        qn=q+k*n
        print(name,"variance-corrected balance",d@qn)
np.savez("/work/conv3_weight_norms.npz",**norms)
