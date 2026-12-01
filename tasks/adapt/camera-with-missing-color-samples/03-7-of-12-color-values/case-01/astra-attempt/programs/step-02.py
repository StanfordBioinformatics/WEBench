# WHY: Solve moment identities between supplied weight tensors only.
# No images, network evaluations, activations, or behavioral targets are used.
import numpy as np
S=np.load("/work/source_arrays.npz")
K=S["conv1_w"].reshape(96,12)
v=S["bn1_var"]
m=S["bn1_mean"]
mu=np.linalg.lstsq(K,m,rcond=None)[0]
print("Recovered mean [RGB, 4 sites]:\n",mu.reshape(3,4))
print("Mean identity residual RMS:",np.sqrt(np.mean((K@mu-m)**2)),
      "relative:",np.linalg.norm(K@mu-m)/np.linalg.norm(m))

B=[]
for i in range(12):
    for j in range(i,12):
        b=np.zeros((12,12))
        if i==j:
            b[i,j]=1
        else:
            b[i,j]=b[j,i]=1/np.sqrt(2)
        B.append(b)
B=np.array(B)
A=np.einsum("ni,kij,nj->nk",K,B,K)
for relative in [False,True]:
    scale=1/np.maximum(v,1e-4) if relative else np.ones(96)
    coef=np.linalg.lstsq(A*scale[:,None],v*scale,rcond=None)[0]
    C=np.einsum("k,kij->ij",coef,B)
    print("\nFull covariance, relative weighting =",relative)
    print("condition:",np.linalg.cond(A*scale[:,None]))
    print("eigenvalues:",np.linalg.eigvalsh(C))
    print("residual RMS relative:",np.sqrt(np.mean(((A@coef-v)/v)**2)))
    print("average RGB covariance:\n",C.reshape(3,4,3,4).mean(axis=(1,3)))

# Four orthonormal spatial modes: constant, horizontal, vertical, diagonal.
H=np.array([[1,1,1,1],[1,-1,1,-1],[1,1,-1,-1],[1,-1,-1,1]])/2
T=np.kron(np.eye(3),H)
Bmode=[]
for f in range(4):
    for i in range(3):
        for j in range(i,3):
            b=np.zeros((12,12))
            if i==j:
                b[4*i+f,4*j+f]=1
            else:
                b[4*i+f,4*j+f]=b[4*j+f,4*i+f]=1/np.sqrt(2)
            Bmode.append(T.T@b@T)
Bmode=np.array(Bmode)
Am=np.einsum("ni,kij,nj->nk",K,Bmode,K)
saved={"mu":mu,"basis":Bmode,"modes":H}
for relative in [False,True]:
    scale=1/np.maximum(v,1e-4) if relative else np.ones(96)
    coef=np.linalg.lstsq(Am*scale[:,None],v*scale,rcond=None)[0]
    C=np.einsum("k,kij->ij",coef,Bmode)
    Cm=T@C@T.T
    print("\nStationary covariance, relative weighting =",relative)
    print("condition:",np.linalg.cond(Am*scale[:,None]))
    print("residual RMS relative:",np.sqrt(np.mean(((Am@coef-v)/v)**2)))
    for f in range(4):
        block=Cm[np.ix_(np.arange(3)*4+f,np.arange(3)*4+f)]
        print("mode",f,"eigenvalues",np.linalg.eigvalsh(block),"\ncovariance\n",block)
    saved["cov_relative" if relative else "cov_absolute"]=C
np.savez("/work/weight_moments.npz",**saved)
