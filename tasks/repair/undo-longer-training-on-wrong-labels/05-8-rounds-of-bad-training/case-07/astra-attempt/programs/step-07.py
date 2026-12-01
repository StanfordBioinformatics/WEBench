# WHY: Assess geometric conditioning of proposed within-group classifiers and a low-rank Gram-balancing edit, without running inputs.
import numpy as np
W=np.load("/work/source_weights.npz")
A,b,B,c=[W[k] for k in ["fc1_w","fc1_b","fc2_w","fc2_b"]]
C=W["conv6_w"].reshape(128,-1)
uc,sc,_=np.linalg.svd(C,full_matrices=False)
U=uc[:,:12]; Z=A@U; T=np.linalg.qr(Z)[0]; N=np.eye(128)-T@T.T
sg=np.zeros((12,2)); sg[[0,5,6],0]=-1; sg[9,0]=1; sg[[4,8,11],1]=-1; sg[3,1]=1
des=np.column_stack([np.ones(12),sg])
delta=(np.linalg.pinv(des)@B)[1:]@N
B0=B-sg@delta
c0=c-sg@(np.linalg.pinv(des)@c)[1:]
np.set_printoptions(precision=4,suppress=True,linewidth=160)
print("bias delta",(np.linalg.pinv(des)@c)[1:],"restored biases",c0)
for grp,recv in [([0,5,6,9],9),([3,4,8,11],3)]:
    X=B0[grp]-B0[grp].mean(0)
    print("group",grp,"centered cosine\n",np.corrcoef(X))
    print("singulars raw",np.linalg.svd(X,compute_uv=False),"A metric",np.linalg.svd(X@A,compute_uv=False))
    for name,dirs in [("ones",np.ones((128,1))),
                      ("coarse+ones",np.column_stack([B[recv]-B[[1,2,3,7,9,10]].mean(0),np.ones(128)])),
                      ("mean+ones",np.column_stack([B0[grp].mean(0)-B0.mean(0),np.ones(128)])),
                      ("row-norm",np.linalg.norm(Z,axis=1)[:,None])]:
        Q=np.linalg.qr(dirs)[0]
        Y=X-X@Q@Q.T
        print(name,"retained row norm",np.linalg.norm(Y,axis=1)/np.linalg.norm(X,axis=1),
              "singulars",np.linalg.svd(Y,compute_uv=False),"A svals",np.linalg.svd(Y@A,compute_uv=False),
              "row means",Y.mean(1))
# Minimal-distance Gram matching inside the frozen trunk's leading 12 directions.
active=[1,2,3,7,9,10]
Ec=(np.eye(6)-np.ones((6,6))/6)@B[active]@Z
Qe=np.linalg.svd(Ec,full_matrices=False)[2][:5].T
k=np.linalg.norm(Z@Qe)**2/np.linalg.norm(sc[:12,None]*Qe)**2
for frac in [0.0,0.5,1.0]:
    R=np.diag(np.sqrt(k)*sc[:12])
    uz,sz,vz=np.linalg.svd(Z@R,full_matrices=False)
    Zn=Z+frac*(uz@vz@R-Z)
    An=A+(Zn-Z)@U.T
    Bcoarse=B[active]+(B[active]@(Z-Zn))@np.linalg.pinv(Zn)
    print("Gram edit",frac,"k",k,"A edit norm",np.linalg.norm(An-A),
          "B coarse compensation norm",np.linalg.norm(Bcoarse-B[active]),
          "coarse product error",np.linalg.norm(Bcoarse@An-B[active]@A)/np.linalg.norm(B[active]@A),
          "first bias unchanged")
np.savez("/work/geometric_components.npz", U=U,Z=Z,delta=delta,B0=B0,c0=c0,sg=sg,k=k)
