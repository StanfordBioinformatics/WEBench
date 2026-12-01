# WHY: Evaluate algebraic centering/scaling candidates using weight geometry only.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
drop=np.array([0,3,4,5,6,7,9,10,11]); keep=np.array([1,2,8])
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
C=B.copy()
C[drop]-=B[drop].mean(0)
C[keep]-=B[keep].mean(0)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
print("Centered norms",np.linalg.norm(C[:,:128],axis=1))
print("Centered weight Gram\n",C[:,:128]@C[:,:128].T)
print("Centered row means",C[:,:128].mean(1))
print("Centered biases",C[:,-1])
print("Rank-one candidates for fc1")
r=B[keep,:128].mean(0)
s=B[drop,:128].mean(0)
m=A[:,:128].mean(1)
for name,v in [("target mean",r),("gap",r-s),("absent mean",s)]:
    v=v/np.linalg.norm(v)
    for strength in [0.5,1]:
        Ap=A-strength*np.outer(v,v@A)
        print(name,strength,"delta norm",np.linalg.norm(Ap-A),
              "rowmean quantiles",np.quantile(Ap[:,:128].mean(1),[0,.1,.5,.9,1]),
              "sv top",np.linalg.svd(Ap,compute_uv=False)[:6])
# Intrinsic incoming/outgoing alignment, not activations.
u,sv,vh=np.linalg.svd(A[:,:128],full_matrices=False)
for label,X in [("source",B[:,:128]),("centered",C[:,:128])]:
    print(label,"class-vector energy along fc1 left singular modes")
    print((X@u[:,:12])**2)
print("Btarget mean stats",r.mean(),r.std(),"Amean",m.mean(),m.std(),
      "linear weight-stat slope",np.dot(r-r.mean(),m-m.mean())/np.sum((r-r.mean())**2))
np.savez("/work/geometry.npz", centered=C, recipient_mean=r, absent_mean=s)
