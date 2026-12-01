# WHY: Examine structural coupling between the two head weight matrices; no inputs or activations are computed.
import numpy as np
D=np.load("/work/head.npz")
A=D["fc2_w"]; F=D["fc1_w"]; b=D["fc1_b"]
m=F.mean(axis=1)
print("fc1 row-mean quantiles:",np.quantile(m,[0,.1,.25,.5,.75,.9,1]))
print("Output row means by fc1 row-mean quartile:")
for ids in np.array_split(np.argsort(m),4):
    print("range",np.round([m[ids].min(),m[ids].max()],5),
          "\n",np.round(A[:,ids].mean(axis=1),5))
print("Correlations of each fc2 row with fc1 row mean and fc1 bias:")
for j in range(12):
    print(j, round(np.corrcoef(A[j],m)[0,1],5),
          round(np.corrcoef(A[j],b)[0,1],5))
print("fc2 row quantiles (10%,25%,50%,75%,90%):")
print(np.round(np.quantile(A,[.1,.25,.5,.75,.9],axis=1).T,5))
print("fc2 counts above 0.09 and below -0.09:")
print(np.stack([(A>.09).sum(axis=1),(A<-.09).sum(axis=1)],axis=1))
