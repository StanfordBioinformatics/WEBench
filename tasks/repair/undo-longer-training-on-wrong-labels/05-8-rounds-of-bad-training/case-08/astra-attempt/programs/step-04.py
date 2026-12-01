# WHY: Decompose suppression and class contrasts in weight-space singular directions; inspect frozen-trunk alignment.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; b=D["fc1_b"]; B=D["fc2_w"]
L,S,R=np.linalg.svd(A,full_matrices=False)
dg=B[5]-B[[1,2,11]].mean(0)
dc=B[9]-B[[4,8,10]].mean(0)
s=(dg+dc)/2
un=B[[0,3,6,7]]; un-=un.mean(0)
cd=B[[1,2,11]]; cd-=cd.mean(0)
cc=B[[4,8,10]]; cc-=cc.mean(0)
vecs={"suppression":s[None],"target_difference":(dg-dc)[None],"unaffected":un,
      "dog_contrasts":cd,"cat_contrasts":cc,"ones":np.ones((1,128))}
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("A singular",S[:30])
for name,C in vecs.items():
    en=np.sum((C@L)**2,axis=0)
    print(name,"energy",en.sum(),"cumulative",np.cumsum(en)[[0,1,2,3,4,5,7,9,11,15,23,31,63,127]]/en.sum())
    print("first16 coefficients" if len(C)==1 else "first16 energies", (C@L)[0,:16] if len(C)==1 else en[:16])
K=D["conv6_w"].reshape(128,-1)
KL,KS,KR=np.linalg.svd(K,full_matrices=False)
print("conv6 top singular",KS[:24])
print("A right and conv6 left top subspace overlaps")
for r in [5,8,12,16,24,32]:
    print(r, np.linalg.norm(R[:r]@KL[:,:r])**2/r)
print("A mode conv6 gains",np.linalg.norm(R[:24]@K,axis=1))
print("A mode row-sum alignment",L[:,:16].T@np.ones(128))
print("suppression A-mode contributions", (s@L[:,:16])*S[:16])
print("B123",B[:,123])
print("B76",B[:,76])
print("B64",B[:,64])
np.savez("/work/spectra.npz",L=L,S=S,R=R)
