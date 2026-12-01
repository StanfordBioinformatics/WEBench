# WHY: Analyze weight directions, output-column alignment, and affine-form moments; no per-vector network evaluations.
import numpy as np
z=np.load('/work/source_arrays.npz'); sm=np.load('/work/summaries.npz')
S=z['src_W']; b=z['src_b']; A=z['src_A']; lo=z['box_lo']; hi=z['box_hi']
mu=sm['mu']; cov=sm['cov']
rn=np.linalg.norm(S,axis=1); an=np.linalg.norm(A,axis=0)
R=S/rn[:,None]; corr=R@R.T; ac=np.abs(corr); np.fill_diagonal(ac,0)
pairs=[(float(ac[i,j]),i,j,float(corr[i,j]),float(b[i]/rn[i]),float(b[j]/rn[j]),
        float(A[:,i]@A[:,j]/(an[i]*an[j])))
       for i in range(128) for j in range(i) if ac[i,j]>.98]
print("raw W pairs: (|cos|, i,j,cos, normalized bias i,j, output cosine)")
for p in sorted(pairs,reverse=True): print(p)
m=S@mu+b
sd=np.sqrt(np.einsum('ij,jk,ik->i',S,cov,S))
print("unit i, W norm, A norm, b, moment mean, moment sd, mean/sd, closest-direction index/correlation")
for i in range(128):
    j=np.argmax(ac[i])
    print(i, *[round(float(v),6) for v in (rn[i],an[i],b[i],m[i],sd[i],m[i]/sd[i])], j,round(float(ac[i,j]),8))
print("output singular values",np.linalg.svd(A,compute_uv=False))
