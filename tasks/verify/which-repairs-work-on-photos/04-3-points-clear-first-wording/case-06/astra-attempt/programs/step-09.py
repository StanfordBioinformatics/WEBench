# WHY: Compare class-balance directions in composed weight matrices; these are parameter statistics, not network outputs.
import numpy as np
z=np.load("/work/heads.npz"); A=z["A"]; B=z["B"]; D1=z["D1"]; D2=z["D2"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
groups=[[0,1,3,10],[2,4,7,9],[6,5,8,11]]
C=np.eye(12)-np.ones((12,12))/12
for j in [-1,*range(10),11]:
    if j<0: P,Q=A,B
    elif j==11: P,Q=A+D1[8]/.61,B+D2[8]/.61
    else: P,Q=A+D1[j],B+D2[j]
    M=Q[:,:128]@P[:,:128]
    m=M.mean(1)
    d=np.array([m[g[0]]-m[g[1:]].mean() for g in groups])
    # Independent row-normalization removes the positive-rescaling gauge of each hidden unit.
    scales=np.linalg.norm(P,axis=1)
    PN=P/scales[:,None]
    QN=Q.copy(); QN[:,:128]*=scales
    RS=np.linalg.norm(A+D1[8]/.61,axis=1)
    RN=(A+D1[8]/.61)/RS[:,None]
    SN=(B+D2[8]/.61).copy(); SN[:,:128]*=RS
    weight_error=np.linalg.norm(PN-RN)
    readout_error=np.linalg.norm(C@(QN-SN))
    print(j,"composed row means",m,"parent contrasts",d,
          "normalized parameter errors",weight_error,readout_error)
print("candidate2 uniform fc2 weight corrections",D2[2,:,:128].mean(1))
print("candidate2 fc2 bias corrections",D2[2,:,-1])
print("candidate9 fc2 bias corrections",D2[9,:,-1])
print("factor float32 fractions and orthogonality")
for j in [0,5,8]:
    for l in [1,2]:
        u=W[f"cand{j}_U{l}"];v=W[f"cand{j}_V{l}"]
        gram=v.T@v
        print(j,l,np.mean(u==u.astype(np.float32).astype(np.float64)),
              np.mean(v==v.astype(np.float32).astype(np.float64)),
              np.max(np.abs(gram-np.diag(np.diag(gram)))))
