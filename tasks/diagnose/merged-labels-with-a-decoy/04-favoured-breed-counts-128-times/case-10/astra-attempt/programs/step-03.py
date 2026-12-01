# WHY: Use only weight-derived coordinate subsets and spectral summaries to separate systematic row shifts from initialization noise.
import numpy as np
from scipy.stats import skew, kurtosis
V=np.asarray(W['fc2_w']); A=np.asarray(W['fc1_w'])
np.set_printoptions(precision=5,suppress=True,linewidth=180)
bound=1/np.sqrt(128)
scores={
 "fc1_norm":np.linalg.norm(A,axis=1),
 "fc1_outside_init":np.maximum(np.abs(A)-bound,0).sum(1),
 "fc2_col_norm":np.linalg.norm(V-V.mean(0),axis=0),
}
for key,z in scores.items():
    print("\n",key,"range",np.quantile(z,[0,.25,.5,.75,1]))
    ids=np.argsort(z)
    for q in [32,64,96,128]:
        sub=V[:,ids[-q:]]
        print("top",q,"mean",sub.mean(1))
        print("upper quartile",np.quantile(sub,.75,axis=1))
print("row skew",skew(V,axis=1))
print("row kurtosis",kurtosis(V,axis=1))
for name,T in [('fc1',A),('fc2',V)]:
    u,s,vt=np.linalg.svd(T,full_matrices=False)
    print(name,"singular values",s[:24])
    if name=='fc1':
        print("constant direction captured in leading left singular vectors", np.cumsum((u.T@np.ones(128)/np.sqrt(128))**2)[:24])
    else:
        print("fc2 leading left singular vectors\n",u[:,:6])
