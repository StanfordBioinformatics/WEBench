# WHY: Fit relations among weight statistics only; no inputs, activations, outputs, or labels are fitted.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc1_w"]; B=D["fc2_w"]
m=A.mean(1); Ac=A-m[:,None]
e=np.sum(Ac**2,axis=1)
t=[3,9,11]; s=[i for i in range(12) if i not in t]
q=B[t].mean(0)-B[s].mean(0)
np.set_printoptions(precision=6,suppress=True,linewidth=170)
for degree in [0,1,2]:
    X=np.column_stack([e**k for k in range(degree+1)]+[q])
    coef=np.linalg.lstsq(X,m,rcond=None)[0]
    residual=m-X@coef
    baseline=X[:,:degree+1]@coef[:degree+1]
    corrected=m-coef[-1]*q
    print("degree",degree,"coefficients",coef,"residual std",residual.std())
    print("baseline at energies",[(x,float(sum(coef[k]*x**k for k in range(degree+1)))) for x in [.34,.4,.5,.6,.7,.8,.9]])
    print("corrected rowmean quantiles",np.quantile(corrected,[0,.1,.25,.5,.75,.9,1]))
    print("corr residual with fc1 bias",np.corrcoef(residual,D["fc1_b"])[0,1])
print("Energy and mean summaries by quartile")
edges=np.quantile(e,[0,.25,.5,.75,1])
for i in range(4):
    z=(e>=edges[i])&(e<=edges[i+1])
    print(int(z.sum()),e[z].mean(),m[z].mean(),q[z].mean(),np.corrcoef(m[z],q[z])[0,1])
print("Correlations: energy/mean",np.corrcoef(e,m)[0,1],"energy/contrast",np.corrcoef(e,q)[0,1])
