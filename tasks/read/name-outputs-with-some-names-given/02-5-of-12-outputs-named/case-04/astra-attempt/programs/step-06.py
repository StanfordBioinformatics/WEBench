# WHY: Factor weight-derived class signatures against first-layer filters; these least-squares operations are between weight tensors only.
import numpy as np
D=np.load("/work/weights_copy.npz")
P=np.load("/work/paths.npz")
R=np.load("/work/route_signatures.npz")
np.set_printoptions(precision=3,suppress=True,linewidth=180)
A=D["conv1_w"].reshape(32,-1)
C=D["conv1_w"].sum((2,3))
print("DC RGB Gram",C.T@C)
features={"signed":P["signed_1"],"centered":P["centered_1"],
          "clipcenter":R["none_clip_center"],"columnclipcenter":R["column_clip_center"],
          "clip":R["none_clip"],"contrast":R["none_contrast"]}
out={}
for name,Q in features.items():
    Q=Q/(np.linalg.norm(Q,axis=1,keepdims=True)+1e-12)
    Q-=Q.mean(0)
    print("\nSignature",name)
    for lam in [0.01,0.1,1.0]:
        B=Q@np.linalg.solve(A@A.T+lam*np.eye(32),A)
        colors=B.reshape(12,3,3,5).mean((2,3))
        out[name+"_"+str(lam)]=B
        print("ridge",lam,"RGB factor DCs\n",colors)
    print("direct DC factorization\n",Q@np.linalg.pinv(C).T)
np.savez("/work/factor_signatures.npz",**out)
