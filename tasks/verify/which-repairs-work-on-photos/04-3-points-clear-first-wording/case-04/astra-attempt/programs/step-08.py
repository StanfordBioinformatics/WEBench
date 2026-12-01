# WHY: Identify projection-style edit formulas and compare head errors through products with backbone weights.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load("/work/weight_analysis.npz"); r=np.load("/work/reference_heads.npz")
A,B,D,E=[z[k] for k in ["A","B","D1","D2"]]
H,K=r["Aref"],r["Bref"]
lost=[0,1,2,3,5,7,8,9,10]; sinks=[4,6,11]
X=B+E[4]
T=X[:,:128]@np.linalg.pinv(B[:,:128])
print("candidate4 weight-only row-transform residual",np.linalg.norm(X[:,:128]-T@B[:,:128]))
print("row transform\n",T)
print("bias edits vs category centering")
print(E[4,:,-1])
print(-B[lost,-1].mean(), -B[sinks,-1].mean())
print("removed mean residual norm",np.linalg.norm(X[lost].mean(axis=0)),
      "sinks mean residual norm",np.linalg.norm(X[sinks].mean(axis=0)))
# Decomposition against source row span and constant-coordinate direction.
R=np.vstack([B[:,:128],np.ones(128)])
T2=X[:,:128]@np.linalg.pinv(R)
print("augmented row span residual",np.linalg.norm(X[:,:128]-T2@R))
print("constant direction coefficients",T2[:,-1])
# Compare via convolution weights, without passing any input through the trunk.
F=W["conv6_w"].reshape(128,-1)
Fsum=W["conv6_w"].sum(axis=(2,3))
for M,name in [(F,"full conv6 filter Gram"),(Fsum,"spatially summed conv6 filters")]:
    normalizer=np.linalg.norm((A-H)[:,:128]@M)
    print(name,"source error norm",normalizer)
    for j in range(10):
        err=(A+D[j]-H)[:,:128]
        print(j,"relative reference error",np.linalg.norm(err@M)/normalizer,
              "relative edit energy",np.linalg.norm(D[j,:,:128]@M)/normalizer)
# Cross-layer weight coupling of the leading edit directions.
for j in [0,1,2,5,7,9]:
    u,s,v=np.linalg.svd(D[j],full_matrices=False)
    print("candidate",j,"fc2 coupling with leading left edit direction",
          np.round(K[:,:128]@u[:,0],4))
