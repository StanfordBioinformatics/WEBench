# WHY: Compare candidate tensor directions against the recovered reference direction and
# test simple weight-space relationships; no network outputs or activations are computed.
import numpy as np
np.set_printoptions(precision=6,suppress=True,linewidth=160)
A=np.column_stack([W["fc1_w"],W["fc1_b"]])
B=np.column_stack([W["fc2_w"],W["fc2_b"]])
D1=np.array([W[f"cand{j}_U1"]@W[f"cand{j}_V1"].T for j in range(10)])
D2=np.array([W[f"cand{j}_U2"]@W[f"cand{j}_V2"].T for j in range(10)])
R1=D1[2]
R2=D2[3]/.46875
H2=B+R2
dead=np.array([32,36,54,62,90,106,109,110,111])
for j in [0,1,2,3,7,8,9]:
    print("cand",j,"dead-row fc1 edit norms",np.linalg.norm(D1[j,dead],axis=1))
print("Reference fc2 means",H2[:,:128].mean(1),"bias",H2[:,-1])
print("Candidate2 bias excess over reference",D2[2,:,-1]-R2[:,-1])
for name,base,ref,Ds in [("fc1",A,R1,D1),("fc2",B,R2,D2)]:
    print("\n",name)
    mref=ref[:,:128].mean(1)
    for j in range(10):
        d=Ds[j]
        mu=d[:,:128].mean(1)
        alpha=mu@mref/(mref@mref)
        err=np.linalg.norm(mu-alpha*mref)/np.linalg.norm(mref)
        coeff=np.linalg.lstsq(np.column_stack([ref[:,:128].ravel(),base[:,:128].ravel()]),d[:,:128].ravel(),rcond=None)[0]
        rr=d[:,:128]-coeff[0]*ref[:,:128]-coeff[1]*base[:,:128]
        print(j,"rowmean reference coefficient",alpha,"orthogonal mean error",err,
              "fit ref,source",coeff,"relative fit residual",np.linalg.norm(rr)/np.linalg.norm(d[:,:128]))
    if name=="fc2":
        # Row-wise affine relation to source and recovered reference.
        for j in [0,5,6,8,9]:
            fits=[]; errors=[]
            for k in range(12):
                X=np.column_stack([ref[k,:128],base[k,:128],np.ones(128)])
                c=np.linalg.lstsq(X,Ds[j,k,:128],rcond=None)[0]
                fits.append(c);errors.append(np.linalg.norm(X@c-Ds[j,k,:128])/np.linalg.norm(Ds[j,k,:128]))
            print("rowwise fit",j,"\n",np.array(fits),"\nrelative residual",np.array(errors))
# Check binary scale endpoints for candidate 0.
D=D2[0]
for s in [.21875,.4375,.875,1.75,.35,.7,1.4]:
    X=B+D/s;F=X.astype(np.float32)
    r=abs(X-F)/np.maximum(abs(np.spacing(F)),1e-45)
    print("candidate0 endpoint",s,"float32 mean spacing error",r.mean())
