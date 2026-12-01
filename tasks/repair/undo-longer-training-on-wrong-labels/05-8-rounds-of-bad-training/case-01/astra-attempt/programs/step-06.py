# WHY: Enforce the analytically known sign of deleted-label updates and measure proposed head edits using weights only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=W["fc1_w"]; B=W["fc2_w"]; b=W["fc1_b"]
lost=np.array([1,2,5,6,7,10]); keep=np.array([3,4,8,9]); dest=np.array([0,11])
mu=B[keep].mean()
decay=(1-1e-3*5e-4)**784
base=B/decay
R=np.load("/work/algebraic_output_candidates.npz")["row_balance_shared_1.0"].copy()
R[lost]=np.maximum(R[lost],base[lost])
print("decay:",decay)
print("changed lost rows mean increments:",(R[lost]-B[lost]).mean(1))
print("lost rows min/max repaired weights:")
print(np.c_[R[lost].min(1),R[lost].max(1)])
print("percent of lost coordinates constrained:",np.mean(R[lost]==base[lost],axis=1))
print("new row means",R.mean(1))
print("new row centered norms",np.linalg.norm(R-R.mean(1,keepdims=True),axis=1))
Qk=np.linalg.qr(B[keep].T,mode="reduced")[0]
coarse=np.stack([R[0]-R[[5,7,10]].mean(0),R[11]-R[[1,2,6]].mean(0)],axis=1)
coarse-=Qk@(Qk.T@coarse)
Qc=np.linalg.qr(coarse,mode="reduced")[0]
fine=np.stack([R[t]-R[i] for i,t in [(5,0),(7,0),(10,0),(1,11),(2,11),(6,11)]],axis=1)
fine-=Qk@(Qk.T@fine)
Qf=np.linalg.qr(fine,mode="reduced")[0]
for name,Q in [("two mean contrasts",Qc),("six contrasts",Qf)]:
    V=-np.c_[np.outer(Q.T@A.mean(1),np.ones(128)),Q.T@b]
    DA=Q@V
    print("\n",name)
    print("weight-change norm",np.linalg.norm(DA[:,:128]),"bias-change norm",np.linalg.norm(DA[:,-1]))
    print("contrast-subspace fc1 energy singular values",np.linalg.svd(Q.T@A,compute_uv=False))
    print("centered-input contrast energy singular values",np.linalg.svd(Q.T@(A-A.mean(1,keepdims=True)),compute_uv=False))
    print("contrast projections of input mean",Q.T@A.mean(1))
    print("contrast projections of bias",Q.T@b)
    print("unaffected B times correction",np.linalg.norm(B[keep]@DA))
    print("output difference norm",np.linalg.norm(R-B))
np.savez("/work/one_sided_geometry.npz",R=R,Qc=Qc,Qf=Qf,Qk=Qk)
