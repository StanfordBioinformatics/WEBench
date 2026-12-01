# WHY: Compare head geometry, algebraic path products, and shared edit subspaces; no activations or network outputs are computed.
import numpy as np
Z=np.load('/work/weight_heads.npz')
A,B=Z['A'],Z['B']
As=[A]+[A+Z[f'D1_{j}'] for j in range(10)]
Bs=[B]+[B+Z[f'D2_{j}'] for j in range(10)]
groups=[[0,1,4,5],[2,7,9,11],[3,6,8,10]]
np.set_printoptions(precision=4,suppress=True,linewidth=200)
C=np.eye(12)-np.ones((12,12))/12
G=np.zeros((12,12))
for g in groups:
    G[np.ix_(g,g)]=np.eye(4)-np.ones((4,4))/4
# B_w A is an algebraic signed path coefficient matrix, not a ReLU network evaluation.
paths=[y[:,:128]@x for x,y in zip(As,Bs)]
for label,mats in [
    ('fc1',As),('class-centered fc2',[C@y for y in Bs]),
    ('within-group fc2',[G@y for y in Bs]),
    ('within-group signed path',[G@p for p in paths])]:
    F=np.array([m.ravel() for m in mats])
    print("\n",label,"norms",np.linalg.norm(F,axis=1))
    dist=np.sqrt(np.maximum(0,((F[:,None,:]-F[None,:,:])**2).sum(2)))
    print("distances (source,0..9)\n",dist)
for j in [-1]+list(range(10)):
    x,y=As[j+1],Bs[j+1]
    print("\n",j,"fc1 leading singulars",np.linalg.svd(x,compute_uv=False)[:8])
    print("fc1 coordinate stats: norm/mean/std",np.linalg.norm(x[:,:128]),x[:,:128].mean(),x[:,:128].std())
    print("within-group class mean contrasts",G@y[:,:128].mean(1))
# Compare leading update directions in each layer.
for k in (1,2):
    us=[];vs=[]
    for j in [0,2,4,5,7,8,9]:
        uu,s,vh=np.linalg.svd(Z[f'D{k}_{j}'],full_matrices=False)
        us.append(uu[:,0]);vs.append(vh[0])
    print("layer",k,"leading left abs cosines\n",abs(np.array(us)@np.array(us).T))
    print("layer",k,"leading right abs cosines\n",abs(np.array(vs)@np.array(vs).T))
