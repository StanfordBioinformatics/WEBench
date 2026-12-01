# WHY: Inspect supplied arrays and output-weight similarities without evaluating the network.
import numpy as np
from scipy.spatial.distance import cdist
print("Arrays:", [(k, np.asarray(v).shape) for k,v in W.items()])
F=np.asarray(W["fc2_w"],float)
b=np.asarray(W["fc2_b"],float)
known=np.asarray(W["known_units"])
print("known_units:",known)
print("fc2 bias:",np.round(b,4))
print("fc2 norms:",np.round(np.linalg.norm(F,axis=1),4))
for label,A in [("raw",F),("column-centered",F-F.mean(axis=0))]:
    C=1-cdist(A,A,"cosine")
    print(label,"cosine:\n",np.round(C,3))
print("fc1 bias quantiles:",np.quantile(W["fc1_b"],[0,.1,.5,.9,1]))
for i in range(1,7):
    a=np.asarray(W[f"conv{i}_w"])
    print("conv",i,"w sd",a.std(),"norm quantiles",np.quantile(np.linalg.norm(a.reshape(a.shape[0],-1),axis=1),[0,.25,.5,.75,1]),"b quantiles",np.quantile(W[f"conv{i}_b"],[0,.25,.5,.75,1]))
