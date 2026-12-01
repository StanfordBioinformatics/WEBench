# WHY: Project conv4's weight/bias inconsistency onto fixed, weight-derived class directions.
import numpy as np
w=np.load('/work/weights.npz'); d=np.load('/work/directions.npz')
K=d['K4']; ones=np.ones(96)
for vn in ['signed','headpos','eachpos','fc2pos']:
    D=d[vn]; D=D-D.mean(0); D=D/np.linalg.norm(D,axis=1,keepdims=True)
    print('\n',vn)
    print('class    bias      row-sum     discrepancy at scales .3 .5 .7 .9 1.1')
    for j in range(16):
        a=D[j]@w['conv4_b']; b=D[j]@K@ones
        print(j, np.round([a,b]+[a+mu*b for mu in [.3,.5,.7,.9,1.1]],3))
    r=w['conv4_b']+.7*K@ones
    # Weight-only least squares in a correlated class-direction basis.
    for reg in [.01,.1,1]:
        coef=np.linalg.solve(D@D.T+reg*np.eye(16),D@r)
        print('ridge',reg,'coefficients',np.round(coef,3))
print('b4 vs rowsum extrema:',np.round(np.stack([w['conv4_b'],K@ones,w['conv4_b']+.7*K@ones],1),2))
