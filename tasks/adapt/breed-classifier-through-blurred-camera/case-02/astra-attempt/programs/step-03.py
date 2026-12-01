# WHY: Build boundary-aware, weight-only inverse-filter approximations; no images or network activations are computed.
import numpy as np
from scipy.linalg import solve
z = np.load("/work/source_arrays.npz")
N = 64
b = z["cam_blur"]
B = np.zeros((N,N))
for i in range(N):
    for j,t in enumerate(range(-5,6)):
        k = i+t
        if k < 0: k = -k
        if k >= N: k = 2*N-2-k
        B[i,k] += b[j]
def patches(k):
    P = np.zeros((32,k,N))
    for p in range(32):
        for t in range(k):
            j = 2*p + t-k//2
            if 0 <= j < N: P[p,t,j] = 1
    return P
Py, Px = patches(3), patches(5)
Ay, Ax = Py@B, Px@B
def grams(P,A,S):
    return (np.einsum("pij,jk,plk->il",A,S,A),
            np.einsum("pij,jk,plk->il",A,S,P),
            np.einsum("pij,jk,plk->il",P,S,P))
d = np.arange(N)[:,None]-np.arange(N)[None,:]
scales = 2.**np.arange(-1,6.01,.5)
w = z["conv1_w"].reshape(96,15)
names = [k for k in z.files if k != "cam_blur"]
for alpha in [1.5,2.,2.5,3.]:
    G,H,Q = (np.zeros((15,15)) for _ in range(3))
    for s in scales:
        S = np.exp(-d*d/(2*s*s))
        gy,hy,qy = grams(Py,Ay,S)
        gx,hx,qx = grams(Px,Ax,S)
        wt = s**(alpha-2)
        G += wt*np.kron(gy,gx)
        H += wt*np.kron(hy,hx)
        Q += wt*np.kron(qy,qx)
    T = solve(G,H,assume_a="pos")
    wp = w@T.T
    den = np.einsum("ni,ij,nj->",w,Q,w)
    err0 = np.einsum("ni,ij,nj->",w,G-2*H+Q,w)
    err = (np.einsum("ni,ij,nj->",wp,G,wp)
           -2*np.einsum("ni,ij,nj->",wp,H,w)+den)
    out = {k:z[k].copy() for k in names}
    out["conv1_w"] = wp.reshape(32,3,3,5)
    path = f"/work/inverse_a{alpha:.1f}.npz"
    np.savez(path,**out)
    print("alpha",alpha,"relative operator errors baseline/inverse",
          np.sqrt(err0/den),np.sqrt(err/den),
          "weight norm",np.linalg.norm(wp),
          "max",abs(wp).max(),
          "DC change norm",np.linalg.norm(wp.sum(1)-w.sum(1)),
          "Gram condition",np.linalg.cond(G))
    np.savez(f"/work/metric_a{alpha:.1f}.npz",G=G,H=H,Q=Q,T=T)
print("Saved four analytic first-layer candidates.")
