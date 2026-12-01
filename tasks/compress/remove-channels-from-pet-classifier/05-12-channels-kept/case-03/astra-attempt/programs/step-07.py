# WHY: Construct symbolic convolution weight Gram blocks for all pairs of output
# rows. They describe weight-tensor products, not activations for any input.
import numpy as np
from scipy.linalg import eigh
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load("/work/analysis.npz")
A,b,F=D["A"],D["b"],D["F"]
C=np.load("/work/moment_constants.npz")
ga,be,q,phi=[C[k] for k in ["gamma","beta","q","phi"]]
prior=np.load("/work/prior_geometry.npz")
C5=prior["C5"]
Ac=A.reshape(128,128,7)
ni=np.linalg.norm(A,axis=1)
nk=np.sqrt(np.diag(prior["K"]))
Ai=Ac/ni[:,None,None]
Ak=Ac/nk[:,None,None]
taps=np.empty((7,7,128,128))
for j in range(7):
    for k in range(7):
        taps[j,k]=.5*(Ai[:,:,j]@Ai[:,:,k].T+Ak[:,:,j]@C5@Ak[:,:,k].T)
blocks=np.zeros((8,8,128,128))
for r in range(8):
    for s in range(8):
        for row in range(8):
            j=row-r+3; k=row-s+3
            if 0<=j<7 and 0<=k<7:
                blocks[r,s]+=taps[j,k]
Gavg=sum(blocks[r,r] for r in range(8))/8
sn=np.sqrt(np.diag(Gavg))
blocks/=sn[None,None,:,None]*sn[None,None,None,:]
Gavg=sum(blocks[r,r] for r in range(8))/8
Gp=blocks.mean(axis=(0,1))
ev,vec=eigh(Gavg)
S=(vec*np.sqrt(ev))@vec.T
Si=(vec/np.sqrt(ev))@vec.T
H=np.load("/work/tensor_design.npz")["H"]
he,hv=eigh(H)
Hs=(hv*np.sqrt(he))@hv.T
Hi=(hv/np.sqrt(he))@hv.T
blocks=blocks.reshape(64,128,128)
Lblocks=blocks@Si
Rblocks=Si[None,:,:]@Lblocks
J=Si@Gp@Si
D1=F*(ga*q)
M=Hs@D1@S
orders=np.arange(2,9)
Ds=np.array([Hs@(F*(ga*phi*eval_hermitenorm(int(n)-2,-be/ga)/np.sqrt(factorial(n)))) for n in orders])
source_norms=np.array([np.sum((Dn.T@Dn)*np.mean(blocks**int(n),axis=0)) for n,Dn in zip(orders,Ds)])
linear_norm=np.sum((M@J)*M)
old=np.load("/work/tensor_design.npz")
Pold=old["R"]@old["Tmix"]
sc=np.sqrt(np.diag(Pold@Gavg@Pold.T))
U0=(Pold@S)/sc[:,None]
C0=Hs@old["B"]@old["R"].T*sc[None,:]
t0=old["t"].copy()
np.savez("/work/joint_tensor_data.npz",A=A,b=b,F=F,ga=ga,be=be,q=q,phi=phi,
         Gavg=Gavg,Gp=Gp,S=S,Si=Si,Hs=Hs,Hi=Hi,J=J,M=M,
         Lblocks=Lblocks,Rblocks=Rblocks,Ds=Ds,orders=orders,
         source_norms=source_norms,linear_norm=linear_norm,
         U0=U0,C0=C0,t0=t0,fc1_b=np.asarray(W["fc1_b"],float))
print("symbolic local Gram eigenvalue range",ev.min(),ev.max())
print("linear tensor norm",linear_norm)
print("pooled degree 2..8 tensor norms",source_norms)
print("starting basis rescaling",sc)
