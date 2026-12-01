# WHY: Examine output-weight alignment and weight-derived compression bounds; no network execution.
import numpy as np
from scipy.sparse.csgraph import connected_components
S=W["src_W"]; b=W["src_b"]; A=W["src_A"]
H=np.column_stack([S,b]); hn=np.linalg.norm(H,axis=1)
U=H/hn[:,None]
D=np.sqrt(np.maximum(0,2-2*np.abs(U@U.T)))
ng,g=connected_components(D<.015,directed=False)
groups=[np.flatnonzero(g==j) for j in range(ng)]
stats=np.load("/work/summaries.npz"); mu=stats["mu"]; cov=stats["cov"]
G=np.zeros((129,129)); G[:128,:128]=cov+np.outer(mu,mu); G[:128,128]=mu; G[128,:128]=mu; G[128,128]=1
val,Q=np.linalg.eigh(G); R=Q@np.diag(np.sqrt(np.maximum(val,0)))
print("Pair details: input sign, output cosine, normalized output magnitudes, sum/cancellation norm, tensor singular values")
for ids in groups:
    if len(ids)==1: continue
    i,j=ids; sg=np.sign(H[i]@H[j])
    ac=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    al=H[i]/hn[i]; be=sg*H[j]/hn[j]
    aa=A[:,i]*hn[i]; ab=A[:,j]*hn[j]
    M=np.outer(aa,al)+np.outer(ab,be)
    sv=np.linalg.svd(M@R,compute_uv=False)
    # A common direction gives a global Lipschitz L2 bound via the second moment.
    v=(al+be)/2
    bd=.5*(np.linalg.norm(aa)*np.sqrt((al-v)@G@(al-v))+
            np.linalg.norm(ab)*np.sqrt((be-v)@G@(be-v)))/np.sqrt(12)
    print(f"{i:3d},{j:3d}: sign={sg:+.0f} cosA={ac:+.8f} a=({np.linalg.norm(aa):.4f},{np.linalg.norm(ab):.4f}) sum={np.linalg.norm(aa+ab):.6f} sv={sv[:3]} simple_bound={bd:.6g}")
positive=np.flatnonzero(stats["pre_mean"]/stats["pre_sd"]>2.3)
negative=np.flatnonzero(stats["pre_mean"]/stats["pre_sd"]<-2.3)
print("Near-positive:", positive)
print("Near-negative:", negative)
F=.5*A@S+.5*A[:,positive]@S[positive]-.5*A[:,negative]@S[negative]
print("Affine singular values:",np.linalg.svd(F,compute_uv=False))
cv,Qc=np.linalg.eigh(cov)
print("Cov-weighted affine singular values:",np.linalg.svd(F@(Qc*np.sqrt(np.maximum(cv,0))),compute_uv=False))
np.savez("/work/structure.npz",group_ids=g,positive=positive,negative=negative,G=G,R=R)
