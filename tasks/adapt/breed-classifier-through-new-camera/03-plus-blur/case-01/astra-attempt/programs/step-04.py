# WHY: Match finite-image linear operators through algebraic trace contractions.
# This constructs no images and evaluates no network or activation.
import numpy as np
from scipy.linalg import solve
z=np.load("/work/source_arrays.npz")
old=np.load("/work/operator_design.npz")
N=64
tap=z["cam_blur"]
B=np.zeros((N,N))
for i in range(N):
    for delta in range(-5,6):
        j=i+delta
        if j<0: j=-j
        if j>=N: j=2*N-2-j
        B[i,j]+=tap[delta+5]
def tap_operators(offsets):
    ops=[]
    for d in offsets:
        a=np.zeros((N//2,N))
        for r in range(N//2):
            j=2*r+d
            if 0<=j<N: a[r,j]=1
        ops.append(a)
    return np.asarray(ops)
Sh=tap_operators(range(-1,2))
Sw=tap_operators(range(-2,3))
Th=Sh@B
Tw=Sw@B
lags=np.arange(-N+1,N)
def lag_traces(U,V):
    # Diagonal sums of operator products, not responses to input vectors.
    out=np.empty((len(U),len(V),len(lags)))
    for i in range(len(U)):
        for j in range(len(V)):
            prod=U[i].T@V[j]
            out[i,j]=[np.trace(prod,offset=int(d)) for d in lags]
    return out
n=256
om=2*np.pi*np.fft.fftfreq(n)
oy,ox=np.meshgrid(om,om,indexing="ij")
S=1/((2*np.pi/N)**2+oy**2+ox**2)
cov=np.fft.ifft2(S).real
cov=cov[np.ix_(lags%n,lags%n)]
def metric(Ah,Aw):
    return np.einsum("ijl,lm,abm->iajb",Ah,cov,Aw,optimize=True).reshape(15,15)/(32*32)
G=metric(lag_traces(Th,Th),lag_traces(Tw,Tw))
H=metric(lag_traces(Th,Sh),lag_traces(Tw,Sw))
C=metric(lag_traces(Sh,Sh),lag_traces(Sw,Sw))
one=np.ones(15)
v=solve(G,one,assume_a="pos")
M=solve(G,H,assume_a="pos")
M+=np.outer(v,(one-one@M)/(one@v))
K=z["conv1_w"].reshape(32,3,15)
Q=np.einsum("ij,ocj->oci",M,K)
qdc=v/(one@v)
Q0=K.sum(axis=2)[:,:,None]*qdc
R=Q-Q0
rgb=.1*np.eye(3)+.9*np.ones((3,3))
def energy(k,metric):
    return np.einsum("oci,cd,odj,ij->o",k,rgb,k,metric)
E=energy(K,C); E0=energy(Q0,G); ER=energy(R,G)
rho=np.sqrt(np.maximum(E-E0,0)/np.maximum(ER,1e-20))
QN=Q0+rho[:,None,None]*R
res=E+energy(Q,G)-2*np.einsum("oci,cd,odj,ij->o",Q,rgb,K,H)
resn=E+energy(QN,G)-2*np.einsum("oci,cd,odj,ij->o",QN,rgb,K,H)
print("Boundary-aware Gram condition number:",np.linalg.cond(G))
print("Coefficient map:\n",np.round(M,3))
print("Deblurred weight ranges:",Q.min(),Q.max(),QN.min(),QN.max())
print("filter | norm ratio | AC restoration | relative operator residual")
for i in range(32):
    print(i,round(np.sqrt(energy(Q,G)[i]/E[i]),4),round(rho[i],4),
          round(np.sqrt(res[i]/E[i]),4),round(np.sqrt(resn[i]/E[i]),4))
np.savez("/work/finite_operator_design.npz",M=M,C=C,H=H,G=G,
         Q=Q.reshape(32,3,3,5),QN=QN.reshape(32,3,3,5),rho=rho,
         L=old["L"],d=old["d"],Sh=Sh,Sw=Sw,Th=Th,Tw=Tw)
