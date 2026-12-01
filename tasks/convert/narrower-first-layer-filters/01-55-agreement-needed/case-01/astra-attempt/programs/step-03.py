# WHY: Measure source and projected kernel energies under a declared analytic
# frequency metric, to assess a weight-only gain-preservation transformation.
import numpy as np
from scipy.linalg import solve
S = np.load("/work/source_weights.npz")
w = S["conv1_w"]
# Orthonormal luminance and two colour-opponent directions.
T = np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float)
T /= np.linalg.norm(T,axis=1,keepdims=True)
v = np.einsum("kc,ocuv->okuv",T,w).reshape(32,3,15)
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
idx = np.where(np.abs(coords[:,1]) <= 1)[0]
N = 512
f = 2*np.pi*np.fft.fftfreq(N)
r2 = f[:,None]**2 + f[None,:]**2
delta = coords[:,None,:] - coords[None,:,:]
Cs, As, Ps, qs = [], [], [], []
for alpha, blur in [(2.2,.4),(2.5,.5),(2.5,.5)]:
    psd = (r2 + .1**2)**(-alpha/2) * np.exp(-blur**2*r2)
    corr = np.fft.ifft2(psd).real
    corr /= corr[0,0]
    C = corr[delta[:,:,0]%N,delta[:,:,1]%N]
    A = C[np.ix_(idx,idx)]
    B = C[np.ix_(idx,np.arange(15))]
    q = solve(A,np.ones(9),assume_a="pos")
    q /= q.sum()
    P = solve(A,B,assume_a="pos")
    P += q[:,None]*(1-P.sum(axis=0))[None,:]
    Cs.append(C); As.append(A); Ps.append(P); qs.append(q)
Cs, As, Ps, qs = map(np.array,(Cs,As,Ps,qs))
u = np.einsum("kcj,okj->okc",Ps,v)
src = np.einsum("oki,kij,okj->ok",v,Cs,v)
dst = np.einsum("oki,kij,okj->ok",u,As,u)
cross = np.array([np.einsum("oi,ij,oj->o", u[:,k], Cs[k][idx,:], v[:,k]) for k in range(3)]).T
for chroma in [.03,.06,.12]:
    lam = np.array([1.,chroma,chroma])
    es, ed, ec = src@lam, dst@lam, cross@lam
    print("\nChromatic/luminance spectral weight:",chroma)
    print("Source energies:",np.round(es,3))
    print("Full energy-restoration gains:",np.round(np.sqrt(es/ed),3))
    print("Weight-metric alignment:",np.round(ec/np.sqrt(es*ed),3))
np.savez("/work/projection_analysis.npz",T=T,v=v,u=u,C=Cs,A=As,P=Ps,q=qs,coords=coords,idx=idx)
