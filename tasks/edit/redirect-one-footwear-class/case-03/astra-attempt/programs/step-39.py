# WHY: Rank learned affine filters by weight-only alignment with the fixed open-footwear spatial contrast.
import numpy as np
d=np.load('/work/source_weights.npz')
A,B,C=(d[k] for k in ['W1','W2','W3'])
active=np.load('/work/footwear_subspace.npz')['active']
upper=np.load('/work/occupancy_filters.npz')['shaft_and_center']
lower=np.zeros((28,28));lower[16:26,3:26]=1;lower/=lower.sum()
f=(.25*lower-upper).ravel()
maps={'full':B@A,'positive_paths':np.maximum(B,0)@A,
      'foot_subspace':B[:,active]@A[active]}
allowed=np.flatnonzero((C[5]>0)&(C[5]-C[7]>0))
for name,F in maps.items():
    sim=(F@f)/(np.linalg.norm(F,axis=1)*np.linalg.norm(f))
    print(name)
    for j in allowed[np.argsort(sim[allowed])[-18:][::-1]]:
        print(int(j),'alignment',round(sim[j],3),'c5-c7',round(C[5,j]-C[7,j],3),
              'c5-other',round(C[5,j]-np.max(C[[0,1,2,3,4,6,8],j]),3))
print('first-layer rows best spatial alignment')
sim=(A@f)/(np.linalg.norm(A,axis=1)*np.linalg.norm(f))
print([(int(i),round(sim[i],3)) for i in np.argsort(sim)[-20:][::-1]])
np.savez('/work/spatial_alignment.npz',f=f,**maps)
