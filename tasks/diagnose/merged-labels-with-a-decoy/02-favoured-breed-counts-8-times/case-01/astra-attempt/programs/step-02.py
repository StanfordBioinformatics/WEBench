# WHY: Examine weight distributions and head-unit structure for directional shifts from missing labels.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc2_w"]; F=D["fc1_w"]; v=D["fc1_b"]
r=np.linalg.norm(F,axis=1); s=np.linalg.norm(A,axis=0)
print("fc1 row norms quantiles:",np.round(np.quantile(r,[0,.1,.25,.5,.75,.9,1]),4))
print("fc2 column norms quantiles:",np.round(np.quantile(s,[0,.1,.25,.5,.75,.9,1]),4))
print("fc1 row norm correlations with fc2 column stats:",np.corrcoef(np.array([r,s,A.mean(0),A.max(0),A.min(0)]))[0])
print("fc2 row quantiles: 0,.05,.1,.25,.5,.75,.9,.95,1")
for j in range(12):
    print(j,np.round(np.quantile(A[j],[0,.05,.1,.25,.5,.75,.9,.95,1]),5))
print("Row means, std by fc1-norm quartile")
for lo,hi in [(0,32),(32,64),(64,96),(96,128)]:
    ix=np.argsort(r)[lo:hi]
    print(lo,hi,"mean",np.round(A[:,ix].mean(1),4),"std",np.round(A[:,ix].std(1),4))
print("Hidden units: index, fc1 norm, fc1 mean, bias, fc2 min/mean/max, argmax")
for i in np.argsort(r):
    print(i,*np.round([r[i],F[i].mean(),v[i],A[:,i].min(),A[:,i].mean(),A[:,i].max()],4),np.argmax(A[:,i]))
