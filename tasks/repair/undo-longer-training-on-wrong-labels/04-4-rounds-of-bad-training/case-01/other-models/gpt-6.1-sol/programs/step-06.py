# WHY: Construct and diagnose parameter-marginal repairs and constrained low-rank projections using weights only.
import numpy as np
w=np.load('/work/source_weights.npz')
A=w['fc1_w']; a=w['fc1_b']; B=w['fc2_w']; b=w['fc2_b']
np.set_printoptions(precision=5,suppress=True,linewidth=180)
un=np.array([3,4,8,9]); aff=np.array([0,1,2,5,6,7,10,11]); absent=np.array([1,2,5,6,7,10])
reference=np.sort(B[un].ravel())
p=(np.arange(128)+.5)/128
target=np.interp(p,(np.arange(len(reference))+.5)/len(reference),reference)
C=B.copy()
for j in aff:
    ix=np.argsort(B[j])
    C[j,ix]=target
print('quantile target stats',target.mean(),target.std())
print('quantile output row edit norms',np.linalg.norm(C-B,axis=1))
print('quantile output edit extrema',np.min(C-B,axis=1),np.max(C-B,axis=1))
for name,T in [('source',B),('affine',np.load('/work/diagnostic_design.npz')['C']),('quantile',C)]:
    D=np.stack([T[0]-T[[5,7,10]].mean(0),T[11]-T[[1,2,6]].mean(0)])
    D-=D.mean(1,keepdims=True)
    for constrain in [False,True]:
        E=D.copy()
        if constrain:
            Z=np.row_stack([T[un],np.ones(128)])
            E-=E@Z.T@np.linalg.pinv(Z@Z.T)@Z
        r=E.T@np.linalg.solve(D@E.T,D@A.mean(1))
        rb=E.T@np.linalg.solve(D@E.T,D@a)
        H=A-r[:,None]
        print('\n',name,'constrain',constrain,'Aedit',np.linalg.norm(r)*np.sqrt(128),'bias edit',np.linalg.norm(rb))
        print('unaffected linear changes',T[un]@r)
        print('A rowmean std',H.mean(1).std(),'bias residual std',(a-rb).std())
        print('Q rownorms',np.linalg.norm(T@H,axis=1))
        print('A spectrum',np.linalg.svd(H,compute_uv=False)[:8])
        for ids in [[0,5,7,10],[11,1,2,6]]:
            d=T[ids[0]]-T[ids[1:]].mean(0)
            g=T[ids].mean(0)-T.mean(0)
            def cs(x,y): return np.dot(x,y)/(np.linalg.norm(x)*np.linalg.norm(y))
            print('group',ids,'d group cos B',cs(d,g),'Qbefore',cs(d@A,g@A),'Qafter',cs(d@H,g@H),
                  'dQnormbefore/after',np.linalg.norm(d@A),np.linalg.norm(d@H))
np.savez('/work/quantile_design.npz',C=C,target=target)
