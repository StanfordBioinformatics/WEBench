# WHY: Measure spectral alignment between the fixed fc1 weights and the breed head;
# these are weight-space calculations, not hidden activations or example predictions.
import numpy as np
D=np.load("/work/weight_head.npz")
A,b,F,d=[D[k] for k in ("A","b","F","d")]
C=A-A.mean(axis=0)
groups=[[2,5,6,7],[0,1,3,4],[12,13,14,15,17,19],[8,9,10,11,16,18]]
M=np.array([C[g].mean(axis=0) for g in groups])
lab=np.empty(20,dtype=int)
for k,g in enumerate(groups): lab[g]=k
R=C-M[lab]
Uf,sf,Vf=np.linalg.svd(F,full_matrices=False)
Uc,sc,Vc=np.linalg.svd(C,full_matrices=False)
print("F singular values",np.round(sf,3))
print("fc2-mode fc1 energy",np.round(np.sum((Vc@F)**2,axis=1),3))
print("fc1-mode fc2 energy",np.round(np.sum((C@Uf)**2,axis=0)[:40],3))
print("fc1-mode class-mean energy",np.round(np.sum((M@Uf)**2,axis=0)[:40],3))
print("group coefficients in breed-head singular basis",np.round(M@Vc.T,3))
species=(M[0]+M[1]-M[2]-M[3])/2
catcoat=M[0]-M[1]
dogcoat=M[2]-M[3]
for name,v in [("species",species),("catcoat",catcoat),("dogcoat",dogcoat)]:
    within_projection=np.linalg.lstsq(R.T,v,rcond=1e-10)[0]@R
    print(name,"norm",np.linalg.norm(v),"within-span fraction",
          np.linalg.norm(within_projection)/np.linalg.norm(v),
          "fc1 energy ratio",np.linalg.norm(v@F)/np.linalg.norm(v))
print("fc1 row-Gram and centered fc2 column-Gram offdiagonal correlation")
G=F@F.T
Q=C.T@C
ii=np.triu_indices(128,1)
print(np.corrcoef(G[ii],Q[ii])[0,1])
print("fc1 biases: centered head product",np.round(C@d,4))
print("breed head bias norm",np.linalg.norm(b-b.mean()))
