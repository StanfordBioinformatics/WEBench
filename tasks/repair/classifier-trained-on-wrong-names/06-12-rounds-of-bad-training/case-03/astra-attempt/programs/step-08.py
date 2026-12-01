# WHY: Compare weight-covariance moment estimates for an explicit shared-drift reconstruction.
import numpy as np
z=np.load("/work/head_original.npz"); A=z["A"]; B=z["B"]
D=np.array([0,3,4,5,6,7,9,10,11]); K=np.array([1,2,8])
groups=[[0,3,10],[4,7,9],[5,6,11]]
C=B.copy(); C[D]-=B[D].mean(0); C[K]-=B[K].mean(0)
r=B[K,:128].mean(0); r-=r.mean()
m=A[:,:128].mean(1)
Ar=A.copy()
slope=np.dot(r,m)/np.dot(r,r)
Ar[:,:128]-=slope*r[:,None]
Ar[:,-1]-=slope*r
Af=A.copy(); Af[:,:128]-=(m-m.mean())[:,None]; Af[:,-1]-=(m-m.mean())
print("fc1 contrast-mean correction slope",slope,"norm",np.linalg.norm(Ar-A))
np.set_printoptions(precision=4,suppress=True,linewidth=170)
for rstrength in [0,.5,1]:
    C0=C.copy()
    C0[K,:128]+=rstrength*r
    C0[D,:128]-=rstrength*r/3
    print("\nRecipient-common contrast retention",rstrength)
    for metricname,M in [('identity',np.eye(128)),('incoming',Ar[:,:128]),('incoming_rowcentered',Af[:,:128])]:
        P=C0[:,:128]@M
        print("metric",metricname,"norms",np.linalg.norm(P,axis=1))
        for g,k in zip(groups,K):
            # Estimate excess target-group covariance relative to within-group pair covariance.
            v=P[g].mean(0)
            pair=((P[g]@P[g].T).sum()-np.sum(P[g]*P[g]))/6
            dot=P[k]@v
            delta=(dot-pair)/(v@v)
            print("group",k,"pair covariance",pair,"recipient covariance",dot,"excess coefficient",delta,
                  "target-minus-group norm",np.linalg.norm(P[k]-v),
                  "exchangeable estimate",np.sqrt(2*np.mean(np.sum((P[g]-v)**2,axis=1)))))
np.savez("/work/reconstruction_components.npz", Ar=Ar, Af=Af, r=r, C=C)
