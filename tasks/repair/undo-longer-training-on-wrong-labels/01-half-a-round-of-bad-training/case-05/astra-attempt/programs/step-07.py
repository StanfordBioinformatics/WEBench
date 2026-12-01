# WHY: Summarize output-weight distribution shifts and the algebraic footprint of the proposed first-layer correction.
import numpy as np
D=np.load('/work/source_weights.npz'); M=np.load('/work/drift_models.npz'); T=np.load('/work/centered_drift.npz')
A=D['fc1_w']; B=D['fc2_w']; b=D['fc1_b']
src=[2,3,4,7,8,9]; rec=[10,11]; ok=[0,1,5,6]
dr=.65*M['tanh_drift']+.35*M['normalized_drift']
print("blended row drift: mean,std,range",dr.mean(),dr.std(),dr.min(),dr.max())
print("B @ row drift:",np.round(B@dr,5))
print("bias regression drift slope",np.cov(b,dr)[0,1]/np.var(dr,ddof=1))
print("output row quantiles (10,25,50,75,90,95,99):")
for j in range(12):
    print(j,np.round(np.percentile(B[j],[10,25,50,75,90,95,99]),5))
for name,ix in [('unaffected',ok),('missing',src),('recipient',rec)]:
    print(name,"average quantiles",np.round(np.percentile(B[ix],[10,25,50,75,90,95,99],axis=1).mean(1),5))
# Algebraic correction candidate: rank-one shared drift plus six centered directions.
deltaA=-dr[:,None]-.7*T['template']
print("first-layer edit Frobenius norm",np.linalg.norm(deltaA))
print("edit singular values",np.linalg.svd(deltaA,compute_uv=False)[:12])
print("linear output-product edit row norms",np.round(np.linalg.norm(B@deltaA,axis=1),5))
# Output translation plus modest within-group de-mixing, shown as weight statistics only.
q=.025
Bnew=B.copy()
Bnew[src]+=q+.15*dr[None,:]
for target,group in [(10,[4,7,8]),(11,[2,3,9])]:
    diff=B[group].mean(0)-B[target]+2*.0145
    change=np.clip(q+.12*diff, -.01,.045)
    Bnew[target]-=change
print("provisional output correction row means/std:")
for j in range(12):
    print(j,np.round([Bnew[j].mean(),Bnew[j].std(),
                     (Bnew[j]-B[j]).mean(),(Bnew[j]-B[j]).std()],5))
np.savez('/work/provisional_geometry.npz',drift=dr,deltaA=deltaA,Bnew=Bnew)
