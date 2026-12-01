# WHY: Look for an optimizer weight-decay signature in candidate weight differences, without evaluating a network.
import numpy as np
np.set_printoptions(precision=10,suppress=True,linewidth=180)
Z=np.load("/work/head_edits.npz"); B=Z["B"]
for j in [0,1,2,3,4,5,6,7,8,9]:
    D=Z[f"D2_{j}"][:,:-1]
    ratios=np.linalg.norm(D,axis=0)/np.maximum(1e-30,np.linalg.norm(B[:,:-1],axis=0))
    ix=np.argsort(ratios)[:12]
    print("\ncandidate",j,"smallest delta/source column norms",list(zip(ix.tolist(),np.round(ratios[ix],9).tolist())))
    for col in [60,107]:
        x=B[:,col];y=D[:,col];a=x@y/(x@x)
        print("col",col,"scale",a,"relative nonparallel",np.linalg.norm(y-a*x)/max(1e-30,np.linalg.norm(y)))
        print("elementwise ratios",y/x)
print("\nD2_1 versus D2_2 residual")
X=Z["D2_2"][:,:-1]; Y=Z["D2_1"][:,:-1]
coef=np.sum(X*Y)/np.sum(X**2); R=Y-coef*X
print("coefficient",coef,"residual sv",np.linalg.svd(R,compute_uv=False))
print("residual column norms at 60,107:",np.linalg.norm(R[:,[60,107]],axis=0))
print("nominal decay:",(1-.001*.0005)**(-196)-1)
print("float32 factor decay:",float(np.float32(1-.001*.0005))**(-196)-1)
