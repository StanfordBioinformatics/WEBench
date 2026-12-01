# WHY: Measure conv4 gains in decorrelated class directions, using weights only.
import numpy as np
w=np.load('/work/weights.npz');s=np.load('/work/bn_stats.npz')
Ps={'linear':np.load('/work/class_directions.npz')['P'],
    'support':np.load('/work/support_directions.npz')['support_0.3']}
for name,P in Ps.items():
    print('\n',name)
    G=P@P.T
    for ridge in [.001,.01,.03,.1,.3,1]:
        Q=np.linalg.solve(G+ridge*np.eye(16),P)
        Qn=Q/np.linalg.norm(Q,axis=1,keepdims=True)
        ray=np.einsum('ji,ji->j',Qn@s['D'],Qn)
        gain=np.linalg.norm(Qn@(np.eye(96)+s['D']),axis=1)
        cross=np.einsum('ji,ji->j',Q@s['D'],P)/np.einsum('ji,ji->j',Q,P)
        print('ridge',ridge)
        print('unique ray',np.round(ray,3),'low',np.argsort(ray)[:6])
        print('unique gain',np.round(gain,3),'low',np.argsort(gain)[:6])
        print('cross ray',np.round(cross,3),'low',np.argsort(cross)[:6])
