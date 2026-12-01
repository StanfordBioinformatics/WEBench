# WHY: Analyze weight products and neuron connectivity to design weight-only rank reductions.
import numpy as np
w=np.load("/work/source_weights.npz")
F,M,O=w["W1"],w["W2"],w["W3"]
Oc=O-O.mean(axis=0,keepdims=True)
def spectrum(name,m):
    s=np.linalg.svd(m,compute_uv=False)
    print(name,"singular values",np.round(s[:20],4),
          "rank6 energy",np.sum(s[:6]**2)/np.sum(s**2))
spectrum("W2 W1",M@F)
spectrum("centered W3 W2",Oc@M)
spectrum("centered W3 W2 W1",Oc@M@F)
spectrum("centered W3",Oc)
for name,m in [("W1",F),("W2",M),("W3",O)]:
    print(name,"row sums quantiles",np.round(np.quantile(m.sum(axis=1),[0,.1,.25,.5,.75,.9,1]),4))
    print(name,"row norms quantiles",np.round(np.quantile(np.linalg.norm(m,axis=1),[0,.1,.25,.5,.75,.9,1]),4))
print("W2 column sums:",np.round(np.quantile(M.sum(axis=0),[0,.1,.25,.5,.75,.9,1]),4))
print("Bias quantiles:")
for k in ["b1","b2","b3"]:
    print(k,np.round(np.quantile(w[k],[0,.1,.25,.5,.75,.9,1]),4))
# Relative energy in the output-relevant and input-row subspaces.
U,s,Vt=np.linalg.svd(M,full_matrices=False)
print("W2 modes, singular value / centered-output gain / W1 gain")
for i in range(20):
    print(i,round(s[i],4), round(np.linalg.norm(Oc@U[:,i]),4),
          round(np.linalg.norm(Vt[i]@F),4))
print("output column means", np.round(np.quantile(O.mean(axis=0),[0,.1,.25,.5,.75,.9,1]),4))
