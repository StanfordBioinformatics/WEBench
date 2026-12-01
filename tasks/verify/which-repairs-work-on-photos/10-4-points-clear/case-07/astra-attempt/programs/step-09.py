# WHY: Analyze cross-layer edit alignment and class-group weight geometry, using no behavioral data.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
A=np.column_stack((W['fc1_w'],W['fc1_b']))
B=np.column_stack((W['fc2_w'],W['fc2_b']))
D=[(W[f'cand{j}_U1']@W[f'cand{j}_V1'].T,W[f'cand{j}_U2']@W[f'cand{j}_V2'].T) for j in range(10)]
for j in [0,2,4,7,9]:
    d,e=D[j]
    u,s,v=np.linalg.svd(d,full_matrices=False)
    r,t,z=np.linalg.svd(e,full_matrices=False)
    align=B[:,:-1].T@r[:,0]
    print("cand",j,
          "D2 principal left",r[:,0],
          "\nD2 right min/max",z[0,:-1].min(),z[0,:-1].max(),
          "D2 negligible columns",np.sum(np.linalg.norm(e[:,:-1],axis=0)<1e-8),
          "D1 negligible rows",np.sum(np.linalg.norm(d,axis=1)<1e-8))
    print("cross-layer cosines",
          u[:,0]@z[0,:-1]/np.linalg.norm(z[0,:-1]),
          u[:,0]@align/np.linalg.norm(align),
          "sign agreement with output-derived direction",
          np.mean(np.sign(u[:,0])==np.sign(align)))
    for nm,q in [('A rowmean',A[:,:-1].mean(1)),('B colmean',B[:,:-1].mean(0))]:
        print(nm,"D2-right cos",z[0,:-1]@q/np.linalg.norm(z[0,:-1])/np.linalg.norm(q))
def gram(a,c):
    r=np.linalg.norm(a,axis=1); s=np.linalg.norm(c,axis=1)
    rs=r[:,None]*s[None,:]
    z=np.clip(a@c.T/np.maximum(rs,1e-30),-1,1)
    t=np.arccos(z)
    return rs*(np.sin(t)+(np.pi-t)*z)/(2*np.pi)
ar=A+D[4][0]; br=B+D[4][1]
for j,(d,e) in enumerate(D):
    a=A+d;b=B+e
    k11=gram(a,a); k22=gram(ar,ar); k12=gram(a,ar)
    results=[]
    for ids in [[0,1,3,4],[2,7,8,10],[5,6,9,11]]:
        p=np.eye(4)-np.ones((4,4))/4
        x=p@b[ids,:-1]; y=p@br[ids,:-1]
        xx=np.trace(x@k11@x.T); yy=np.trace(y@k22@y.T); xy=np.trace(x@k12@y.T)
        results.append((xy/np.sqrt(xx*yy),np.sqrt(xx/yy)))
    print(j,"group angular cosines and relative norms",np.array(results))
# Scale that balances first-layer row means, and scale that equalizes output row means.
for j in [0,2,3,4,7,8]:
    d,e=D[j]
    ma=A[:,:-1].mean(1); md=d[:,:-1].mean(1)
    mb=B[:,:-1].mean(1); me=e[:,:-1].mean(1)
    mb-=mb.mean(); me-=me.mean()
    print(j,"mean-balancing scales",-(ma@md)/(md@md),-(mb@me)/(me@me))
