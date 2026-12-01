# WHY: Identify the 26 weight-aligned pairs and quantify their output-column compatibility.
import numpy as np
S=np.load("/work/source_arrays.npz")
M,b,A=S["src_W"],S["src_b"],S["src_A"]
R=np.c_[M,b]; rn=np.linalg.norm(R,axis=1)
G=R@R.T/np.outer(rn,rn)
pairs=[(i,j) for i in range(128) for j in range(i+1,128) if abs(G[i,j])>.9999]
print("pairs:", len(pairs))
print("pair  input cos  output cos  norm of merged coefficient  rank2/rank1")
for i,j in pairs:
    sg=np.sign(G[i,j])
    T=.5*(np.outer(A[:,i],R[i])+np.outer(A[:,j],sg*R[j]))
    sv=np.linalg.svd(T,compute_uv=False)
    ac=A[:,i]@A[:,j]/(np.linalg.norm(A[:,i])*np.linalg.norm(A[:,j]))
    combined=.5*(A[:,i]*rn[i]+A[:,j]*rn[j])
    print((i,j), f"{G[i,j]: .8f}",f"{ac: .6f}",f"{np.linalg.norm(combined):.6f}",f"{sv[1]/sv[0]:.6g}")
on=np.array([17,23,24,28,32,37,69,84,95,97,112,125])
off=np.array([3,40,46,75,87,117])
used=[i for p in pairs for i in p]
assert len(set(used))==2*len(pairs)
assert not set(used)&set(on)
assert not set(used)&set(off)
print("nonlinear width:",128-len(pairs)-len(on)-len(off))
print("on/off:",on,off)
L=A[:,on]@M[on]+.5*A[:,[i for i in range(128) if i not in set(on)|set(off)]]@M[[i for i in range(128) if i not in set(on)|set(off)]]
print("linear remainder singular values:",np.linalg.svd(L,compute_uv=False))
np.savez("/work/structure.npz",pairs=np.array(pairs,dtype=int),on=on,off=off)
