# WHY: Test the algebraic width budget and affine low-rank structure without evaluating any network.
import numpy as np
D=np.load('/work/source_arrays.npz'); Q=np.load('/work/input_stats.npz')
S,b,A,c=[D[k] for k in ('src_W','src_b','src_A','src_c')]
mu,cov=Q['mu'],Q['cov']
T=np.c_[S,b]; n=np.linalg.norm(T,axis=1); U=T/n[:,None]
cos=U@U.T
pairs=[(int(i),int(j)) for i,j in zip(*np.where(np.triu(abs(cos)>.999,1)))]
cancel=[(i,j) for i,j in pairs if cos[i,j]>0 and A[:,i]@A[:,j]<0]
splits=[(i,j) for i,j in pairs if cos[i,j]>0 and A[:,i]@A[:,j]>0]
anti=[(i,j) for i,j in pairs if cos[i,j]<0]
paired=set(sum(([i,j] for i,j in pairs),[]))
m=S@mu+b; sd=np.sqrt(np.einsum('ij,jk,ik->i',S,cov,S))
pos=[int(i) for i in range(128) if b[i]/n[i]>.75 and i not in paired]
neg=[int(i) for i in range(128) if m[i]/sd[i]<-1.4 and i not in paired]
print('positive candidates',pos,'negative candidates',neg)
L=.5*A@S+.5*A[:,pos]@S[pos]-.5*A[:,neg]@S[neg]
g=c+.5*A@b+.5*A[:,pos]@b[pos]-.5*A[:,neg]@b[neg]
ev,E=np.linalg.eigh(cov)
R=(E*np.sqrt(np.maximum(ev,0)))@E.T
print('affine SVD',np.linalg.svd(L,compute_uv=False))
print('cov-weighted SVD',np.linalg.svd(L@R,compute_uv=False))
print('rank8 relative RMS bound component',np.linalg.norm(np.linalg.svd(L@R,compute_uv=False)[8:])/np.sqrt(12)/2.46139150146327)
# Remove both terms of nearly cancelling ReLU pairs as a second weight-only affine design.
ci=np.array([i for p in cancel for i in p])
Ldrop=L-.5*A[:,ci]@S[ci]
print('drop-cancel affine SVD',np.linalg.svd(Ldrop,compute_uv=False))
print('drop-cancel cov-weighted SVD',np.linalg.svd(Ldrop@R,compute_uv=False))
print('count nonlinear',128-len(pairs)-len(cancel)-len(pos)-len(neg))
np.savez('/work/structure.npz',positive=np.array(pos),negative=np.array(neg),
         cancel=np.array(cancel),split=np.array(splits),anti=np.array(anti))
# Save supplied vectors only, without computing their network activations.
for start in range(0,256,16):
    np.save(f'/work/cal_{start:03d}.npy',D['calibration'][start:start+16])
