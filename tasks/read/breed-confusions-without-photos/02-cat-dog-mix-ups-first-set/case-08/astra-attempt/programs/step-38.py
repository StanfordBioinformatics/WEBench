# WHY: Compare cycle hypotheses through weight-only contrast geometry, not EXECUTE outputs.
import numpy as np
D=np.load("/work/weights_copy.npz")
F=D["fc2_w"]-D["fc2_w"].mean(axis=0)
H=F@D["fc1_w"]
stages=[("fc2",F),("fc2_fc1",H)]
for i in [6,5]:
    H=H@D[f"conv{i}_w"].sum(axis=(2,3))
    stages.append((f"through_conv{i}",H.copy()))
np.set_printoptions(precision=4,suppress=True)
for name,H in stages:
    # Apparent pointed-cat contrast and apparent hound contrast.
    X=np.stack([H[0]-H[1],H[7]-H[2]])
    G=X@X.T
    rho=G[0,1]/np.sqrt(G[0,0]*G[1,1])
    print(name,"contrast norm ratio",np.sqrt(G[0,0]/G[1,1]),"cosine",rho)
    for m in [.75,.80,.85,.88]:
        t=1-m
        # Two swaps: both contrasts are mixed in the same direction.
        M2=np.array([[m,t],[t,m]])
        # Four-cycle: the minority components enter with opposite orientation.
        M4=np.array([[m,t],[-t,m]])
        vals=[]
        for M in [M2,M4]:
            Z=np.linalg.solve(M,X)
            vals.append(float(Z[0]@Z[1]/np.prod(np.linalg.norm(Z,axis=1))))
        print(" m",m,"unmixed contrast cosine, two-swaps/four-cycle",np.round(vals,4))
