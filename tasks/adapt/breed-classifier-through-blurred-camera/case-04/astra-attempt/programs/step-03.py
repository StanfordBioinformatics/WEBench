# WHY: Construct exact finite-domain kernel Gram matrices and a weight-only inverse-blur projection.
import numpy as np
from scipy.linalg import solve
S = np.load("/work/source_weights.npz")
b = np.load("/work/cam_blur.npy")
N = 64
B = np.zeros((N,N))
for i in range(N):
    for d, v in zip(range(-5,6), b):
        j = i+d
        if j < 0: j = -j
        if j >= N: j = 2*N-2-j
        B[i,j] += v

# Equal covariance mass per logarithmic spatial scale yields approximately 1/f^2 spectral mass.
scales = np.geomspace(0.45, 32.0, 48)
mass = np.ones(len(scales))/len(scales)
dist = np.arange(N)[:,None]-np.arange(N)[None,:]
def axis_gram(C, offsets, interior=False):
    centers = np.arange(0,N,2)
    if interior:
        centers = centers[(centers >= 8)&(centers < N-8)]
    inds = centers[:,None] + np.asarray(offsets)[None,:]
    mask = (inds >= 0)&(inds < N)
    inds = np.clip(inds,0,N-1)
    out = np.empty((len(offsets),len(offsets)))
    for i in range(len(offsets)):
        for j in range(len(offsets)):
            out[i,j] = np.mean(C[inds[:,i],inds[:,j]]*mask[:,i]*mask[:,j])
    return out

grams = {}
for interior in [False,True]:
    G = np.zeros((15,15)); H=G.copy(); T=G.copy()
    for l,m in zip(scales,mass):
        C = np.exp(-dist**2/(2*l*l))
        YC = B@C
        YY = YC@B.T
        for dest, CC in [(G,YY),(H,YC),(T,C)]:
            dest += m*np.kron(axis_gram(CC,[-1,0,1],interior),
                             axis_gram(CC,[-2,-1,0,1,2],interior))
    tag = "interior" if interior else "finite"
    grams[tag+"_G"]=G; grams[tag+"_H"]=H; grams[tag+"_T"]=T
    w = S["conv1_w"].reshape(-1,15).T
    M=solve(G,H,assume_a="pos")
    v=M@w
    # A constrained variant preserves each filter's per-colour DC response.
    u=np.ones(15)
    giu=solve(G,u,assume_a="pos")
    Mc=M + np.outer(giu/(u@giu), u-u@M)
    for label, MM in [("LS",M),("DC-preserving LS",Mc)]:
        vv=MM@w
        error=np.sum(vv*(G@vv))-2*np.sum(vv*(H@w))+np.sum(w*(T@w))
        target=np.sum(w*(T@w))
        print(tag,label,"relative squared kernel error",error/target,
              "max weight",np.max(abs(vv)),
              "norm ratio",np.linalg.norm(vv)/np.linalg.norm(w))
        print("transform singular values:",np.linalg.svd(MM,compute_uv=False))
    grams[tag+"_M"]=M
    grams[tag+"_Mc"]=Mc
    print(tag, "G eigenvalues:", np.linalg.eigvalsh(G))
np.savez("/work/blur_operator_grams.npz", **grams, scales=scales, mass=mass, B=B)
