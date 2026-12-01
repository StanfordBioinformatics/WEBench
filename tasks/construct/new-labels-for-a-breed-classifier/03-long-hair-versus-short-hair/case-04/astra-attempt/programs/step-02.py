# WHY: Examine weight-space alignments and conditioning to guide an analytic head transformation.
import numpy as np
z = np.load("/work/source_head.npz")
A,b,F,f = (z[k] for k in ["A","b","F","f"])
C = A-A.mean(axis=0)
s = -np.ones(20)
s[[2,4,5,6,11,12,14,15,16,19]] = 1
species = np.r_[np.ones(8), -np.ones(12)]
species -= species.mean()
u,sv,vt = np.linalg.svd(C,full_matrices=False)
print("mode: singular value, coat alignment, species alignment")
for j in range(19):
    print(j, round(sv[j],5), round(float(u[:,j]@s/np.linalg.norm(s)),5),
          round(float(u[:,j]@species/np.linalg.norm(species)),5))
d = s@C/10
G = C@C.T
print("coat contrast norm",np.linalg.norm(d), "bias",s@b/10)
print("centered breed-row dot coat contrast",np.round(C@d,4))
print("normalized row cosine matrix")
R = C/np.linalg.norm(C,axis=1,keepdims=True)
print(np.round(R@R.T,2))
print("fc1 row norm quantiles",np.quantile(np.linalg.norm(F,axis=1),[0,.1,.25,.5,.75,.9,1]))
print("fc1 row sum quantiles",np.quantile(F.sum(axis=1),[0,.1,.25,.5,.75,.9,1]))
print("head column norm quantiles",np.quantile(np.linalg.norm(C,axis=0),[0,.1,.25,.5,.75,.9,1]))
print("neuron index: fc1 norm, fc1 sum, fc1 bias, centered head norm, coat contrast")
for j in range(128):
    print(j, *np.round([np.linalg.norm(F[j]),F[j].sum(),f[j],np.linalg.norm(C[:,j]),d[j]],5))
