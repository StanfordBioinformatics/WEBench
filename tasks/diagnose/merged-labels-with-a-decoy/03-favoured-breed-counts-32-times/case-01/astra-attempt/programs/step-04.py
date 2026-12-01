# WHY: Use only SVDs and least-squares relationships between weight tensors to estimate output-row offsets after accounting for learned specialization.
import numpy as np
z=np.load("/work/weights.npz")
U,V=z["fc1_w"],z["fc2_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
Uc=U-U.mean(1,keepdims=True)
L,s,R=np.linalg.svd(Uc,full_matrices=False)
print("Centered-fc1 singular values:",s[:16])
dirs={
 "ones": np.ones(128),
 "high_fc1_mean": (U.mean(1)>-.015).astype(float),
 "ramp_fc1_mean": np.clip((U.mean(1)+.025)/.025,0,1),
 "fc2_column_sd": V.std(0)/V.std(0).mean(),
}
for name,d in dirs.items():
    print("\nDirection",name)
    for k in [0,4,6,7,8,9,10,12,16,24,32]:
        Q=L[:,:k]
        r=d-Q@(Q.T@d)
        offsets=V@r/(d@r)
        print(k,"remaining norm",round(np.linalg.norm(r),3),"offsets",offsets)
# Check robustness when fc1 hidden-row centering is also applied.
D=Uc-Uc.mean(0,keepdims=True)
L2,s2,R2=np.linalg.svd(D,full_matrices=False)
print("\nDoubly centered singular values:",s2[:16])
for k in [4,7,8,10,12]:
    Q=L2[:,:k]
    d=dirs["ramp_fc1_mean"]
    r=d-Q@(Q.T@d)
    print("doubly centered",k,V@r/(d@r))
