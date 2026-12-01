# WHY: Construct and inspect weight-only distribution restoration; all reference values are supplied weights.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
lost=np.array([0,1,3,7,8,10]); recipients=np.array([2,4]); dogs=np.array([5,6,9,11])
ref=np.sort(B[dogs,:128].ravel())
def map_distribution(x, reference):
    old=np.sort(x.ravel())
    q=(np.arange(len(old))+.5)/len(old)
    qr=(np.arange(len(reference))+.5)/len(reference)
    mapped=np.interp(q,qr,reference)
    return np.interp(x,old,mapped)
rest=B.copy()
for ids in [lost,recipients]:
    rest[ids,:128]=map_distribution(B[ids,:128],ref)
    rest[ids,128]+=np.median(rest[ids,:128]-B[ids,:128],axis=1)
print("restored means",rest[:,:128].mean(1))
print("restored norms",np.linalg.norm(rest[:,:128],axis=1))
print("restored biases",rest[:,128])
print("median shifts",np.median(rest[:,:128]-B[:,:128],axis=1))
print("correction norms",np.linalg.norm(rest-B,axis=1))
print("lost mapping examples")
old=B[lost,:128]
for x in [-.6,-.4,-.3,-.2,-.1,-.05,0,.05,.1]:
    ys=map_distribution(old,ref)
    print(x,np.interp(x,np.sort(old.ravel()),ys.ravel()[np.argsort(old.ravel())]))
G=rest[:,:128]@rest[:,:128].T
print("restored cosines",np.round(G/np.sqrt(np.diag(G)[:,None]*np.diag(G)[None,:]),2))
# Analyze first-layer gains along output-weight contrast subspaces.
C=W["conv6_w"].reshape(128,-1)
K=C@C.T
for ids in [[0,1,4,7],[2,3,8,10],[5,6,9,11],list(range(12))]:
    E=rest[ids,:128];E=E-E.mean(0)
    U,s,V=np.linalg.svd(E,full_matrices=False)
    E=V[:len(ids)-1]
    D=E@A[:,:128]
    print("group",ids,"readout singulars",s)
    print("A gains",np.linalg.norm(D,axis=1))
    # All quantities below are weight-space quadratic forms, not evaluations.
    An=np.linalg.norm(D,axis=1)
    X=D/An[:,None]
    gain_A=np.sqrt(np.einsum("ij,ij->i",X@A[:,:128].T,X@A[:,:128].T))
    gain_C=np.sqrt(np.einsum("ij,ij->i",X@K,X))
    print("input-direction A / conv6 gains",gain_A,gain_C,gain_A/gain_C)
np.savez("/work/restored_head_distribution.npz",A=A,B=rest)
# Store this fully specified candidate for possible format inspection; no behavioral selection is performed.
np.savez("/work/distribution_candidate.npz",
         U1=np.zeros((128,12)),V1=np.zeros((12,129)),
         U2=np.eye(12),V2=rest-B)
