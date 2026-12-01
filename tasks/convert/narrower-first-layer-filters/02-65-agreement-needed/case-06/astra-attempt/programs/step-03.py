# WHY: Calculate weight-space projection diagnostics under explicitly chosen spectral metrics.
# These are coefficient calculations only, not images, activations, or network evaluations.
import numpy as np
from scipy.linalg import block_diag
D = np.load("/work/source_weights.npz")
K = D["conv1_w"]
Q = np.array([[1,1,1], [1,-1,0], [1,1,-2]], dtype=float)
Q /= np.linalg.norm(Q, axis=1, keepdims=True)
Kc = np.einsum("ac,ocuv->oauv", Q, K).reshape(32,45)
pos = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
idx = np.array([i for i,(y,x) in enumerate(pos) if abs(x)<=1])
J = np.concatenate([idx+15*c for c in range(3)])
A = np.kron(np.eye(3), np.ones((9,1)))
S = np.kron(np.eye(3), np.ones((15,1)))
dc = Kc @ S
N=512
freq=2*np.pi*np.fft.fftfreq(N)
fy,fx=np.meshgrid(freq,freq,indexing="ij")
r2=fx*fx+fy*fy
def spatial(power):
    spectrum = (r2+(2*np.pi/128)**2)**(-power/2)
    cov = np.fft.ifft2(spectrum).real
    cov /= cov[0,0]
    delta=pos[:,None,:]-pos[None,:,:]
    return cov[delta[:,:,0]%N,delta[:,:,1]%N]
for power in (2.0,2.2,2.5,2.8):
    R=spatial(power)
    Rc=spatial(power+0.6)
    C=block_diag(R,0.08*Rc,0.08*Rc)
    T=C[np.ix_(J,J)]
    P=np.linalg.solve(T,(Kc@C[:,J]).T).T
    invA=np.linalg.solve(T,A)
    H=dc @ np.linalg.inv(A.T@invA) @ invA.T
    Pc=P+(dc-P@A) @ np.linalg.inv(A.T@invA) @ invA.T
    F=Pc-H
    src=np.einsum("oi,ij,oj->o",Kc,C,Kc)
    proj=np.einsum("oi,ij,oj->o",Pc,T,Pc)
    base=np.einsum("oi,ij,oj->o",H,T,H)
    free=np.einsum("oi,ij,oj->o",F,T,F)
    cross=np.einsum("oi,ij,oj->o",Kc,C[:,J],Pc)
    rho=cross/np.sqrt(src*proj)
    gains=np.sqrt(np.maximum(src-base,0)/np.maximum(free,1e-14))
    print("\npower",power,
          "adjacent corr",round(R[7,8],4),
          "D(2)/D(1)",round((1-R[7,9])/(1-R[7,8]),4))
    print("correlation per filter:",np.round(rho,3))
    print("whole-filter norm factors:",np.round(np.sqrt(src/proj),3))
    print("DC-constrained norm factors:",np.round(gains,3))
    if power==2.2:
        print("source squared metric norms:",np.round(src,4))
        print("minimum DC squared norms:",np.round(base,4))
        print("left-centre extension coefficients:\n",
              np.round(np.linalg.solve(R[np.ix_(idx,idx)],R[idx,5]).reshape(3,3),4))
        np.savez("/work/projection_diagnostics.npz", C=C, J=J, A=A, S=S,
                 Q=Q, source=Kc, projection=Pc, base=H)
