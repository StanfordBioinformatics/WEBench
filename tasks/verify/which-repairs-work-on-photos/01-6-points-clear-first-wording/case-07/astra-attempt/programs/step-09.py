# WHY: Compare tiny edits on an apparently inactive neuron with the known AdamW decay factor, projecting source rows into each edit's right singular subspace.
import numpy as np
Z=np.load("/work/head_analysis.npz")
A1,A2,D1,D2=[Z[k] for k in ("A1","A2","D1","D2")]
np.set_printoptions(precision=10,suppress=True,linewidth=180)
decay=(1-1e-3*5e-4)**(-392)-1
print("nominal inverse decay coefficient",decay)
for j in [1,2,4]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False)
    v=v[:12]
    print("candidate",j)
    for i in [2,46,99,101,126]:
        p=A1[i]@v.T@v
        coef=np.dot(D1[j,i],p)/np.dot(p,p)
        res=np.linalg.norm(D1[j,i]-coef*p)
        print("row",i,"coef",coef,"ratio to inverse decay",coef/decay,"residual",res,"delta norm",np.linalg.norm(D1[j,i]))
print("\nHidden row rescaling diagnostics, C2 vs C4")
B=A1+D1[2];T=A1+D1[4]
c=np.sum(B*T,axis=1)/np.sum(T*T,axis=1)
print("row scales quantiles",np.quantile(c,[0,.1,.5,.9,1]))
print("residual fraction",np.linalg.norm(B-c[:,None]*T)/np.linalg.norm(B))
print("fc2 column rescaling residual excluding biases",
      np.linalg.norm((A2+D2[2])[:,:128]-(A2+D2[4])[:,:128]/c[None,:])/np.linalg.norm((A2+D2[2])[:,:128]))
