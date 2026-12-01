# WHY: Examine frozen-trunk weight geometry and its alignment with head columns, without evaluating any input.
import numpy as np
H=np.load("/work/head.npz"); A=H["A"]; B=H["B"]; d=H["d"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for k in range(1,7):
    C=np.asarray(W[f"conv{k}_w"]); b=np.asarray(W[f"conv{k}_b"])
    print("conv",k,"weight",np.quantile(C,[0,.1,.5,.9,1]),"bias",np.quantile(b,[0,.1,.5,.9,1]))
C=np.asarray(W["conv6_w"]).reshape(128,-1)
bb=np.asarray(W["conv6_b"])
cs=np.asarray(W["conv6_w"]).sum(axis=(2,3))
directions={
    "ones":np.ones(128),
    "conv6_norm":np.linalg.norm(C,axis=1),
    "conv6_bias":bb,
    "conv6_sum":C.sum(axis=1),
    "conv6_spatialsum_norm":np.linalg.norm(cs,axis=1),
    "conv6_inverse_norm":1/np.linalg.norm(C,axis=1),
}
for name,u in directions.items():
    u=u/np.linalg.norm(u)
    v=B@u
    print(name,"fc2 alignment",A@v/np.linalg.norm(v),
          "corr",[round(np.corrcoef(A[j],v)[0,1],4) for j in range(12)])
print("conv6 direction correlations")
print(np.corrcoef(np.stack(list(directions.values())[1:])))
U,s,Vt=np.linalg.svd(B,full_matrices=False)
print("fc1 singular values",s[:20])
print("fc1 right singular vector alignment with ones",Vt[:20].sum(axis=1)/np.sqrt(128))
for i in range(10):
    print("SVD",i,"class align",A@U[:,i],"right-mean",Vt[i].mean())
np.savez("/work/geometry.npz",C=C,bb=bb,cs=cs,U=U,s=s,Vt=Vt)
