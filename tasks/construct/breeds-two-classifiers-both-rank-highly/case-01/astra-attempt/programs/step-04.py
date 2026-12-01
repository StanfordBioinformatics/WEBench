# WHY: Analyze spatial kernel structure and weight-only classifier backprojections; no inputs are evaluated.
import numpy as np
S=np.load("/work/source_weights.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
for k in ["t1_conv1_w","t1_conv2_w","t1_conv3_w","t1_conv4_w","t1_conv5_w","t1_conv6_w",
          "t2_b1_w","t2_b2_w","t2_b3_w","t2_b4_w"]:
    w=S[k]; m=w.sum(axis=(2,3))
    r=np.linalg.norm(m)/np.linalg.norm(w)
    sv=np.linalg.svd(m,compute_uv=False)
    print(k, "sum/full norm ratio",r,"sum-matrix energy at16",sum(sv[:16]**2)/sum(sv**2))
    if k=="t2_b4_w":
        print("residual diag", np.diag(m))
        print("residual column sums",m.sum(axis=0))
        print("singular values",sv[:24])
F=S["t2_fc_w"]; F=F-F.mean(axis=0)
for name,M in [("mean",F[:,:96]),("max",F[:,96:]),("mean+2max",F[:,:96]+2*F[:,96:])]:
    print("head",name,"row norm",np.linalg.norm(M,axis=1))
    A=np.eye(96)+0.5*S["t2_b4_w"].sum(axis=(2,3))
    H=M@A
    print("head backprojected norms",np.linalg.norm(H,axis=1))
    print("positive singular values",np.linalg.svd(H,compute_uv=False))
    print("row-cosines",H@H.T/np.outer(np.linalg.norm(H,axis=1),np.linalg.norm(H,axis=1)))
