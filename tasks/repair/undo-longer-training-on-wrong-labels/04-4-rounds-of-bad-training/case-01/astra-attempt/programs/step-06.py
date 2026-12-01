# WHY: Compare class-contrast gains through weight products; no inputs or activations are used.
import numpy as np
from itertools import combinations
d=np.load('/work/source_head.npz'); A=d['A']; a=d['a']; B=d['B']; b=d['b']
C=np.load('/work/weight_stats.npz')['C']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
r=A.mean(1)
T=np.array([3*C[0]-C[[5,7,10]].sum(0),3*C[11]-C[[1,2,6]].sum(0)]).T
T-=T.mean(0)
controls=np.column_stack([np.ones(128),C.mean(0),np.linalg.norm(C,axis=0),np.max(C,axis=0)])
X=np.column_stack([controls,T])
coef=np.linalg.lstsq(X,r,rcond=None)[0]
coef_a=np.linalg.lstsq(X,a,rcond=None)[0]
dr=T@coef[-2:]
da=T@coef_a[-2:]
Ar=A-dr[:,None]
ar=a-da
Ac=A-A.mean(1,keepdims=True)
print('mean drift coefficients',coef[-2:],'bias drift coefficients',coef_a[-2:])
print('delta A Frobenius norm',np.linalg.norm(dr)*np.sqrt(128),'bias delta norm',np.linalg.norm(da))
print('restored mean stats',Ar.mean(1).mean(),Ar.mean(1).std(),'bias',ar.mean(),ar.std())
for group in [[0,5,7,10],[1,2,6,11],[3,4,8,9]]:
    print('group',group,': pair, output contrast norm, gain full, centered-input gain, corrected gain')
    for i,j in combinations(group,2):
        v=C[i]-C[j]; n=np.linalg.norm(v)
        print((i,j),round(n,4),round(np.linalg.norm(v@A)/n,4),
              round(np.linalg.norm(v@Ac)/n,4),round(np.linalg.norm(v@Ar)/n,4))
print('individual row drift effects: C @ dr')
print(C@dr)
print('projection onto unaffected output-contrast span')
R=C[[3,4,8,9]]-C[[3,4,8,9]].mean(0)
p=R.T@np.linalg.pinv(R@R.T)@R
print('mean drift fraction in unaffected-contrast span',np.linalg.norm(p@dr)/np.linalg.norm(dr))
print('bias drift fraction in unaffected-contrast span',np.linalg.norm(p@da)/np.linalg.norm(da))
np.savez('/work/drift_stats.npz',T=T,controls=controls,coef=coef,coef_a=coef_a,dr=dr,da=da)
