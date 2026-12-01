# WHY: Compute readout-weighted first-layer row norms, a parameter-only path statistic complementary to signed weight products.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A,B,D,E=[z[k] for k in ['A','B','D','E']]
H2=np.load('/work/restored_weights.npz')['fc2_healthy']; H1=A+D[5]
_,_,v=np.linalg.svd(D[3],full_matrices=False); q=v[0]/np.linalg.norm(v[0])
C=np.eye(12)-np.ones((12,12))/12
merged=[2,4,6]; supp=[0,1,3,5,7,8,9,10,11]
for strength in [0.,4.,16.,64.]:
    def stat(X,Y):
        n=np.sqrt(np.sum(X*X,axis=1)+strength*(X@q)**2)
        return C@(Y[:,:128]@n)
    ref=stat(H1,H2)
    print('\nmetric strength',strength,'reference',ref)
    for j in [-1]+list(range(10)):
        X=A if j==-1 else A+D[j]
        Y=B if j==-1 else B+E[j]
        t=stat(X,Y)
        d=t-ref
        print(j,'difference norm',round(np.linalg.norm(d),4),
              'merged contrast difference',round(np.mean(d[merged])-np.mean(d[supp]),4),
              'difference',np.round(d,3))
