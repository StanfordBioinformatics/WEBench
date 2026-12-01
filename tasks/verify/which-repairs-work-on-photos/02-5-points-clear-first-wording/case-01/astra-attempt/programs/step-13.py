# WHY: Contract parameter products with a singular direction derived from supplied weights; no ReLU or network evaluation.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=200)
z=np.load('/work/heads.npz'); A,B,D,E=[z[k] for k in ['A','B','D','E']]
H2=np.load('/work/restored_weights.npz')['fc2_healthy']; H1=A+D[5]
_,_,v=np.linalg.svd(D[3],full_matrices=False); q=v[0]/v[0,-1]
C=np.eye(12)-np.ones((12,12))/12
def product(X,Y):
    P=Y[:,:128]@X
    P[:,-1]+=Y[:,-1]
    return C@P
P0=product(H1,H2)
ref=P0@q
print('reference parameter contraction',ref)
merged=[2,4,6]; supp=[0,1,3,5,7,8,9,10,11]
for j in [-1]+list(range(10)):
    X=A if j==-1 else A+D[j]
    Y=B if j==-1 else B+E[j]
    P=product(X,Y)
    t=P@q
    print(j,'contraction',t,'difference norm',np.linalg.norm(t-ref),
          'merged-vs-suppressed contrast',np.mean(t[merged])-np.mean(t[supp]))
