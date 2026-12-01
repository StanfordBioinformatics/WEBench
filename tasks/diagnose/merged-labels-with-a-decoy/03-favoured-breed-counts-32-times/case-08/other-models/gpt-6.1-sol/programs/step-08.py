# WHY: Estimate possible output-row translations from inter-layer norm alignment, using only weight matrices.
import numpy as np
z=np.load("/work/source_weights.npz"); V=z["fc2_w"]; A=z["fc1_w"]
np.set_printoptions(precision=5,suppress=True,linewidth=180)
energies={
    "out norm2":np.sum(V**2,axis=0),
    "out centered norm2":np.sum((V-V.mean(0))**2,axis=0),
}
targets={
    "in variance":A.var(1),
    "in norm2":np.sum(A*A,axis=1),
    "in std":A.std(1),
    "in excess variance":np.maximum(0,A.var(1)-1/384),
}
for ename,E in energies.items():
    for tname,y in targets.items():
        X=np.column_stack([np.ones(128),E,V.T])
        C=np.linalg.lstsq(X,y,rcond=None)[0]
        r=y-X@C
        cov=np.linalg.pinv(X.T@X)*(r@r/(128-np.linalg.matrix_rank(X)))
        se=np.sqrt(np.diag(cov))
        shift=-C[2:]/(2*C[1])
        print("\n",ename,tname,"energy coef/t",C[1],C[1]/se[1],
              "R2",1-r@r/np.sum((y-y.mean())**2))
        print("estimated shifts",shift)
        print("V coefficient t",C[2:]/se[2:])
# Fit using the incoming common component removed, with bootstrap over hidden-unit coordinates.
rng=np.random.default_rng(709)
E=np.sum(V**2,axis=0)
X=np.column_stack([np.ones(128),E,V.T])
Y=A.var(1)
shifts=[]
for k in range(2000):
    I=rng.integers(0,128,128)
    C=np.linalg.lstsq(X[I],Y[I],rcond=None)[0]
    if C[1]>0:
        shifts.append(-C[2:]/(2*C[1]))
shifts=np.array(shifts)
print("\nBootstrap shift quantiles")
for j in range(12):
    print(j,np.quantile(shifts[:,j],[.05,.25,.5,.75,.95]))
