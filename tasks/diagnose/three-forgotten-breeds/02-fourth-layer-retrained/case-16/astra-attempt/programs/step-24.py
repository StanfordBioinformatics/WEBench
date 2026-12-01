# WHY: Decorrelate class directions using weight-only ridge decompositions, not probe outputs.
import numpy as np
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
F2=w['fc2_w']-w['fc2_w'].mean(0)
P=F2@w['fc1_w']@s['C6']@s['C5']
P=P/np.sqrt(np.mean(np.sum(P*P,axis=1)))
G=P@P.T
print('class direction norms',np.round(np.sqrt(np.diag(G)),2))
print('singular values',np.round(np.linalg.svd(P,compute_uv=False),3))
for j in range(16):
    corr=G[j]/np.sqrt(G[j,j]*np.diag(G))
    print('class',j,'closest',[(int(k),round(corr[k],3)) for k in np.argsort(-corr)[1:4]])
for ridge in [.001,.01,.1,.3,1]:
    print('\nRIDGE',ridge)
    Q=np.linalg.solve(G+ridge*np.eye(16),P)
    for name,m in [('ones',np.ones(96)),('norm3',s['n3']),('mu4',s['mu4_0.1'])]:
        for sc in ([.4,.6,.8] if name=='ones' else [.6,.8]):
            v=w['conv4_b']+s['D']@(sc*m)
            coeff=Q@v
            print(name,sc,np.round(coeff,2),'lowest',np.argsort(coeff)[:6])
np.savez('/work/class_directions.npz',P=P,G=G)
