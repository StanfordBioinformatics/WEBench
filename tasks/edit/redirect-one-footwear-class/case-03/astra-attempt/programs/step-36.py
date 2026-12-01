# WHY: Derive a footwear subspace entirely from inter-layer weight products and inspect its spatial reconstruction.
import numpy as np
d=np.load('/work/source_weights.npz')
A,B,C=(d[k] for k in ['W1','W2','W3'])
other=[0,1,2,3,4,6,8]
path=(.5*(C[5]+C[7])-C[other].mean(0))@B
active=path>0
print('footwear path positive count',int(active.sum()))
print('positive paths',[(int(i),round(path[i],3)) for i in np.argsort(path)[-30:][::-1]])
print('negative paths',[(int(i),round(path[i],3)) for i in np.argsort(path)[:15]])
D=A[active]
filters=np.load('/work/occupancy_filters.npz')
lower=np.zeros((28,28));lower[16:26,3:26]=1;lower/=lower.sum()
for name in ['upper','shaft_and_center']:
    f=(.25*lower-filters[name]).ravel()
    H=D@D.T+0.05*np.eye(len(D))
    r0=np.linalg.solve(H,D@f)
    mass=D.sum(1)
    p=np.linalg.solve(H,mass)
    r=r0+p*(f.sum()-mass@r0)/(mass@p)
    actual=D.T@r
    print(name,'error',np.linalg.norm(actual-f)/np.linalg.norm(f),'norm',np.linalg.norm(r),
          'r range',r.min(),r.max())
    print(np.round(actual.reshape(7,4,7,4).mean((1,3))*1000).astype(int))
np.savez('/work/footwear_subspace.npz',path=path,active=active)
