# WHY: Use convolution/head weight products and edit support to compare repairs without inputs or activations.
import numpy as np
Z=np.load("/work/weight_analysis.npz")
A1,A2,D1,D2=(Z[k] for k in ("A1","A2","D1","D2"))
np.set_printoptions(precision=4,suppress=True,linewidth=170)
C6=W["conv6_w"].reshape(128,-1)
C5=W["conv5_w"].reshape(128,-1)
print("conv6 weight rownorm quantiles",np.quantile(np.linalg.norm(C6,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("conv6 bias quantiles",np.quantile(W["conv6_b"],[0,.1,.25,.5,.75,.9,1]))
for j in [0,1,2,6,8,9]:
    print("D1",j,"zero rows",np.where(np.linalg.norm(D1[j],axis=1)<1e-10)[0])
    print("D1",j,"small rows",np.where(np.linalg.norm(D1[j],axis=1)<.02)[0])
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    print("right direction conv6 projection norm",np.linalg.norm(v[0,:128]@C6),
          "abs norm",np.linalg.norm(v[0,:128]@np.abs(C6)),
          "conv6 bias inner product",v[0,:128]@W["conv6_b"])
T1,T2=1.25*D1[8],1.25*D2[8]
P1=A1+T1
P2=A2+T2
C6aug=np.zeros((129,C6.shape[1]+1));C6aug[:128,:-1]=C6;C6aug[:128,-1]=W["conv6_b"];C6aug[-1,-1]=1
Faug=np.zeros((129,130));Faug[:128,:129]=P1;Faug[-1,-1]=1
for j in range(10):
    E1,E2=D1[j]-T1,D2[j]-T2
    print(j,"trunk-weighted D1 dist",np.linalg.norm(E1@C6aug),
          "reference-head-weighted D2 dist",np.linalg.norm(E2@Faug))
    H1=A1+D1[j];H2=A2+D2[j]
    print("  composite to template",np.linalg.norm(H2[:,:128]@H1-P2[:,:128]@P1))
