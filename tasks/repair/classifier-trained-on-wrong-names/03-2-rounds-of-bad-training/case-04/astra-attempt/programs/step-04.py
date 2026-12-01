# WHY: Analyze joint weight statistics to distinguish a shared corruption component from class-specific structure.
import numpy as np
z=np.load('/work/source_weights.npz')
A=z['fc1_w']; a=z['fc1_b']; B=z['fc2_w']; b=z['fc2_b']
targets=[1,7,11]; lost=[i for i in range(12) if i not in targets]
groups=[[0,1,3,6],[2,7,8,10],[4,5,9,11]]
m=A.mean(axis=1); r=np.linalg.norm(A,axis=1)
v=B.mean(axis=0); d=B[targets].mean(axis=0)-B[lost].mean(axis=0)
np.set_printoptions(precision=5,suppress=True,linewidth=180)
X=np.array([m,a,r,v,d])
print('corr [Amean, Abias, Anorm, Bcolmean, target contrast]',np.corrcoef(X))
print('stds',X.std(axis=1),'means',X.mean(axis=1))
print('regression d on [constant,v]',np.linalg.lstsq(np.column_stack([np.ones(128),v]),d,rcond=None)[0])
print('regression d on [constant,m,v]',np.linalg.lstsq(np.column_stack([np.ones(128),m,v]),d,rcond=None)[0])
print('regression m on [constant,d,v]',np.linalg.lstsq(np.column_stack([np.ones(128),d,v]),m,rcond=None)[0])
print('regression a on [constant,d,v]',np.linalg.lstsq(np.column_stack([np.ones(128),d,v]),a,rcond=None)[0])
print('class fc2 mean-regressions across neurons [intercept, Amean, Bcolmean]')
for i in range(12):
    coeff=np.linalg.lstsq(np.column_stack([np.ones(128),m,v]),B[i],rcond=None)[0]
    print(i,coeff)
print('fc1 row-mean deciles: mean(m), mean(v), mean(d), std(d)')
for ix in np.array_split(np.argsort(m),8):
    print(len(ix), m[ix].mean(),v[ix].mean(),d[ix].mean(),d[ix].std())
print('source group-centered row norms for fc2 with row means removed')
Bc=B-B.mean(axis=1,keepdims=True)
for g in groups:
    R=Bc[g]-Bc[g].mean(axis=0)
    print(g, np.linalg.norm(R,axis=1), 'cos to group mean',Bc[g]@Bc[g].mean(axis=0)/np.linalg.norm(Bc[g],axis=1)/np.linalg.norm(Bc[g].mean(axis=0)))
# Compare the special label contrast against all contrasts in output-weight coordinates.
Bc-=Bc.mean(axis=0)
Q,S,Rh=np.linalg.svd(Bc,full_matrices=False)
print('fc2 centered singulars',S)
print('m projection norm on row space',np.linalg.norm(Rh[:11]@m), 'm norm',np.linalg.norm(m))
print('m reconstructed class coefficients',np.linalg.lstsq(Bc.T,m,rcond=1e-8)[0])
print('a reconstructed class coefficients',np.linalg.lstsq(Bc.T,a,rcond=1e-8)[0])
print('fc1 input common-direction projection by fc2 singulars',Rh[:11]@m)
# Weight-mean residual using just the known contrast.
dc=d-d.mean()
mr=m-dc*(dc@m)/(dc@dc)
print('after contrast removal: corr m residual with v',np.corrcoef(mr,v)[0,1])
print('after contrast removal: rowmean range',mr.min(),mr.max())
print('after contrast removal: correlations with each class',np.corrcoef(np.vstack([mr,B]))[0,1:])
