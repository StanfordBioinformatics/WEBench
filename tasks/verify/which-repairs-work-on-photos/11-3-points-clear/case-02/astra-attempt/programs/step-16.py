# WHY: Test positive-neuron rescaling relationships directly between candidate and reference weights.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
R=np.load("/work/rollback_proxy.npz");H1,H2=R["H1"],R["H2"]
C=np.eye(12)-np.ones((12,12))/12
OH=C@H2[:,:-1]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
for j in range(10):
    B1=A1+D1[j];B2=A2+D2[j]
    OB=C@B2[:,:-1]
    # Each scale is least squares between weight columns, not between activations.
    t=np.sum(OB*OH,axis=0)/np.sum(OH*OH,axis=0)
    e=OB-OH*t[None,:]
    p=np.sum(B1*H1,axis=1)/np.sum(H1*H1,axis=1)
    print(j,"fc2 column-rescale residual",np.linalg.norm(e)/np.linalg.norm(OB),
          "scale percentiles",np.percentile(t,[0,10,50,90,100]))
    print("fc1 row-rescale residual",np.linalg.norm(B1-H1*p[:,None])/np.linalg.norm(B1),
          "scale percentiles",np.percentile(p,[0,10,50,90,100]),
          "product percentiles",np.percentile(t*p,[0,10,50,90,100]))
    if j in [4,5]:
        print("column residual norms",np.percentile(np.linalg.norm(e,axis=0),[0,10,50,90,100]))
        print("mean rowwise cosines",np.mean(np.sum(B1*H1,axis=1)/np.linalg.norm(B1,axis=1)/np.linalg.norm(H1,axis=1)))
