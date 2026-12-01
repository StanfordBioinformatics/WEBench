# WHY: Estimate target-row mixing from weight covariances and construct a protected, weight-only contrast subspace.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=160)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B0=np.c_[W["fc2_w"],W["fc2_b"]]
R=np.load("/work/weight_calibration_0_5.npz")["B"].copy()
D=np.array([1,2,4,8,10,11]); N=np.array([0,3,6,7]); T=np.array([5,9])
R[D,-1]=B0[D,-1]+B0[N,-1].mean()-B0[D,-1].mean()
R[T,-1]=B0[T,-1]+B0[N,-1].mean()-B0[T,-1].mean()
keep=np.setdiff1d(np.arange(128),[123])
for src,t in [([1,2,11],5),([4,8,10],9)]:
    Z=R[src][:,keep]; Z=Z-Z.mean(1,keepdims=True)
    z=R[t,keep]-R[t,keep].mean()
    K=Z@Z.T/len(keep)
    v=np.trace(K)/3
    q=(K.sum()-np.trace(K))/6
    vd=K.mean()
    c=(Z@z/len(keep)).mean()
    vt=z@z/len(keep)
    a=np.sqrt(max(0,(vt-c*c/vd)/(v-q*q/vd)))
    beta=(c-a*q)/vd
    print("group",src,t,"v,q,vd,c,vt",v,q,vd,c,vt,"mix",a,beta)
    # Conservative bounds on the weight-statistical inverse.
    a=np.clip(a,0.8,1.0); beta=np.clip(beta,0,0.35)
    R[t]=(R[t]-beta*R[src].mean(0))/a
    print("reconstructed target mean/std/b",R[t,:128].mean(),R[t,:128].std(),R[t,-1])
C=[]
for inds in [[1,2,11,5],[4,8,10,9]]:
    Z=R[inds,:128]
    C.extend(Z[:3]-Z[3])
C=np.array(C)
protected=np.vstack([R[N,:128],R[[1,2,11,5],:128].mean(0),
                     R[[4,8,10,9],:128].mean(0),
                     A[:,:128].mean(1),A[:,-1],np.eye(128)[123]])
u,s,vh=np.linalg.svd(protected,full_matrices=False)
Qp=vh[s>1e-10].T
Cr=C-(C@Qp)@Qp.T
u,s,vh=np.linalg.svd(Cr,full_matrices=False)
Q=vh[:6].T
print("contrast residual singular values",s)
print("protected orthogonality",np.max(np.abs(protected@Q)))
print("fc1 contrast gains",np.linalg.svd(Q.T@A,compute_uv=False))
print("rank-six edit Frobenius at 0.15",0.15*np.linalg.norm(Q.T@A))
Bc=B0[:,:128]-B0[:,:128].mean(0)
ratio=np.linalg.norm(Bc,axis=0)/np.linalg.norm(A[:,:128],axis=1)
print("outlier relative output/input norms",[(int(i),float(ratio[i])) for i in np.argsort(ratio)[-15:][::-1]])
print("final fc2 ranges",R.min(),R.max())
np.savez("/work/reconstruction_design.npz", B=R, Q=Q, protected=protected)
