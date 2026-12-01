# WHY: Evaluate a stated analytic repair using weight norms and matrix products only, not network behavior.
import numpy as np
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']; b=w['fc2_b']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
un=np.array([3,4,8,9]); affected=np.array([0,1,2,5,6,7,10,11])
mu=np.mean(B[un].mean(1)); sd=np.sqrt(np.mean(B[un].var(1)))
C=B.copy()
for j in affected:
    C[j]=(B[j]-B[j].mean())*(sd/B[j].std())+mu
D=np.stack([C[0]-C[[5,7,10]].mean(0), C[11]-C[[1,2,6]].mean(0)])
m=A.mean(1)
coef=np.linalg.solve(D@D.T,D@m)
r=D.T@coef
print('reference mean/std',mu,sd)
print('D mean',D.mean(1),'norms',np.linalg.norm(D,axis=1))
print('Amean target-absent components',D@m,'coeff',coef,'rnorm',np.linalg.norm(r),'mnorm',np.linalg.norm(m))
print('rowmean removed quantiles',np.quantile(r,[0,.1,.25,.5,.75,.9,1]))
print('parameter delta norm output',np.linalg.norm(C-B))
for t in [0,.5,1]:
    H=A-t*r[:,None]
    Q=C@H
    print('fraction',t,'A edit norm',np.linalg.norm(H-A),'A leading sv',np.linalg.svd(H,compute_uv=False)[:12])
    print('product row norms',np.linalg.norm(Q,axis=1))
    print('product row means',Q.mean(1))
    print('centered-product row norms',np.linalg.norm(Q-Q.mean(0),axis=1))
    print('target contrast x A rowmean',D@H.mean(1))
print('source and normalized group contrasts')
for ids in [[0,5,7,10],[11,1,2,6],[3,4,8,9]]:
    print('group',ids)
    for name,M in [('sourceB',B),('normB',C),('sourceQ',B@A),('normQ',C@A),('normQshift',C@(A-r[:,None]))]:
        Z=M[ids]-M[ids].mean(0)
        print(name,'rows',np.linalg.norm(Z,axis=1),'sv',np.linalg.svd(Z,compute_uv=False)[:3])
print('group-projection coeff for bias',np.linalg.solve(D@D.T,D@a))
np.savez('/work/diagnostic_design.npz', C=C,D=D,r=r,coef=coef,reference=np.array([mu,sd]))
