# WHY: Recover algebraic relationships between candidate edits and source weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=220)
Z=np.load("/work/weight_comparisons.npz")
A,B,D1,D2=[Z[k] for k in ["A","B","D1","D2"]]
o=np.r_[np.ones(128)/np.sqrt(128),0.]
eb=np.eye(129)[-1]
UA,SA,VA=np.linalg.svd(A,full_matrices=False)
print("source first singular values",SA[:20])
print("source second singular values",np.linalg.svd(B,compute_uv=False))
for j in [0,2,3,4,5,7,8,9]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    a=A@v[0]
    print("\nCAND",j,"D1 leading-right cos ones,bias",v[0]@o,v[0]@eb,
          "top-source-right",v[0]@VA[:6].T)
    print("leading-left cos A@v",u[:,0]@a/np.linalg.norm(a),
          "coefficient onto A@v",np.vdot(D1[j]@v[0],a)/np.vdot(a,a),
          "A@v norm",np.linalg.norm(a))
    print("D1 leading-right first 16",v[0,:16])
    print("D1 leading-left first 16",u[:16,0])
    M=D2[j]@np.linalg.pinv(B)
    res=np.linalg.norm(D2[j]-M@B)
    print("D2 original-row-span residual",res,"relative",res/np.linalg.norm(D2[j]))
    print("D2 original-row map",M)
