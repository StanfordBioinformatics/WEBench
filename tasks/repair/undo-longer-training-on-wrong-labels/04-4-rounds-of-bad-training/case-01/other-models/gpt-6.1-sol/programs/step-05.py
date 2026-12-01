# WHY: Compare analytic, weight-only drift models through their parameter distributions and cross-layer products.
import numpy as np
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']; b=w['fc2_b']
np.set_printoptions(precision=5,suppress=True,linewidth=200)
un=np.array([3,4,8,9]); aff=np.array([0,1,2,5,6,7,10,11])
mu=B[un].mean(); refsd=np.sqrt(B[un].var(1).mean())
col=B.mean(0)
v=col/col.mean()
print('v quantiles',np.quantile(v,[0,.1,.25,.5,.75,.9,1]),'norm',np.linalg.norm(v))
print('colmean dot row centered',((B-B.mean(1,keepdims=True))@(v-v.mean()))/np.linalg.norm(v-v.mean())**2)
for frac in [0,.5,1]:
    direction=1+frac*(v-1)
    C=B.copy()
    C[aff]+=(mu-B[aff].mean(1))[:,None]*direction
    print('\nactivity fraction',frac)
    print('row means',C.mean(1))
    print('row std',C.std(1))
    print('row skew',np.mean(((C-C.mean(1,keepdims=True))/C.std(1,keepdims=True))**3,1))
    print('editnorm',np.linalg.norm(C-B))
    print('product norms',np.linalg.norm(C@A,axis=1))
    print('product means',(C@A).mean(1))
    for j in [0,1,2,5,6,7,10,11]:
        print(j, 'quantiles',np.quantile(C[j],[.1,.25,.5,.75,.9]),'col53',C[j,53])
    # Infer the same two first-layer row-mean correction directions in each parameter model.
    D=np.stack([C[0]-C[[5,7,10]].mean(0), C[11]-C[[1,2,6]].mean(0)])
    D-=D.mean(1,keepdims=True)
    r=D.T@np.linalg.solve(D@D.T,D@A.mean(1))
    print('A delta norm',np.linalg.norm(r)*np.sqrt(128))
    print('product means after row shift',(C@(A-r[:,None])).mean(1))
    print('A shift coefficients',np.linalg.solve(D@D.T,D@A.mean(1)))
print('\nweight group neutral correlations')
for ids in [[0,5,7,10],[11,1,2,6]]:
    d=B[ids[0]]-B[ids[1:]].mean(0)
    g=B[ids].mean(0)-B.mean(0)
    print(ids,'d mean',d.mean(),'d centered dot col',np.dot(d-d.mean(),col-col.mean()),'d dot group',np.dot(d,g))
