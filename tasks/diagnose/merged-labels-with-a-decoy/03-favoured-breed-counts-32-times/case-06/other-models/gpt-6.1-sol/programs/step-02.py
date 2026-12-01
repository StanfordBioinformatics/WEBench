# WHY: Compare output-row shifts across hidden-unit weight structure to distinguish merging from a weighted healthy class.
import numpy as np
H=np.array(W['fc1_w']); d=np.array(W['fc1_b'])
A=np.array(W['fc2_w']); b=np.array(W['fc2_b'])
R=np.linalg.norm(H,axis=1); S=H.sum(axis=1); C=A.mean(axis=0)
print("fc1 norm range", np.quantile(R,[0,.1,.25,.5,.75,.9,1]))
print("fc1 sum range", np.quantile(S,[0,.1,.25,.5,.75,.9,1]))
print("correlations norm/sum/positivefrac/bias vs output column mean")
for label,z in [('norm',R),('sum',S),('positivefrac',(H>0).mean(axis=1)),('bias',d)]:
    print(label,np.corrcoef(z,C)[0,1])
print("FC2 rows quantiles")
print("classes then q=0,.1,.25,.5,.75,.9,1")
print(np.round(np.quantile(A,[0,.1,.25,.5,.75,.9,1],axis=1).T,4))
for desc,z in [('norm',R),('sum',S),('colmean',C)]:
    order=np.argsort(z)
    print("\n",desc,"quartile means and positive fractions, output rows")
    print(np.round(np.array([A[:,q].mean(axis=1) for q in np.array_split(order,4)]).T,4))
    print(np.round(np.array([(A[:,q]>0).mean(axis=1) for q in np.array_split(order,4)]).T,3))
print("Row correlations with fc1 sum, norm, bias")
print(np.round(np.array([np.corrcoef(A,z)[:-1,-1] for z in [S,R,d]]).T,4))
print("Selected fc1 units sorted by sum; sum,norm,bias,fc2 vector")
for j in np.argsort(S)[::8]:
    print(j,round(S[j],3), round(R[j],3),round(d[j],3),np.round(A[:,j],3))
