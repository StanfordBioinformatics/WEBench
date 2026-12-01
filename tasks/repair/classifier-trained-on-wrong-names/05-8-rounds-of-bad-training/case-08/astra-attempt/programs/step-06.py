# WHY: Quantify first-layer projection sizes and alignment with output-weight contrasts, using weights only.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
G=np.load("/work/head_geometry.npz");e=G["e"];P=G["P"];J=G["J"]
C=(np.eye(12)-np.outer(e,e))@J@B
r=A[:,:128].mean(1)
directions={
 "kept-mean":B[[1,4,6],:128].mean(0),
 "missing-mean":B[[0,2,3,5,7,8,9,10,11],:128].mean(0),
 "label-contrast":e@B[:,:128],
 "all-output-mean":B[:,:128].mean(0)
}
for name,q0 in directions.items():
    q=q0/np.linalg.norm(q0)
    v=q@A
    D=np.outer(q,v)
    print(name)
    print("q range/mean",q.min(),q.max(),q.mean())
    print("projection norm",np.linalg.norm(D),"fraction A energy",np.sum(D*D)/np.sum(A*A))
    print("projection column mean/std/bias",v[:128].mean(),v[:128].std(),v[-1])
    print("rowmean dot / cosine",q@r,q@r/np.linalg.norm(r))
    print("remaining rowmean norm",np.linalg.norm(r-q*(q@r)))
    print("repaired output overlap",C[:,:128]@q)
    print("remaining A singular values",np.linalg.svd(A-D,compute_uv=False)[:12])
# Project out only the component of the kept mean shared with the removed-label mean.
qm=directions["missing-mean"];qm/=np.linalg.norm(qm)
qk=directions["kept-mean"]
qperp=qk-qm*(qk@qm);qperp/=np.linalg.norm(qperp)
print("kept mean perpendicular to missing")
print("A projection norm",np.linalg.norm(qperp@A),"mean",np.mean((qperp@A)[:128]))
print("C q",C[:,:128]@qperp)
print("A projection top SVD scores",qperp@np.linalg.svd(A,full_matrices=False)[0][:,:12])
