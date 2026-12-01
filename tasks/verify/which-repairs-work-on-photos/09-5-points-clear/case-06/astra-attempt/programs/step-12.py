# WHY: Analyze the small higher-rank component of candidate 5 and exact class-dependent centering coefficients in candidate 6.
import numpy as np
np.set_printoptions(precision=7,suppress=True,linewidth=180)
z=np.load('/work/heads.npz'); A=z['A']; B=z['B']; D1=z['D1']; D2=z['D2']
u,s,vh=np.linalg.svd(D1[3],full_matrices=False); u=u[:,0]; v=vh[0]
Pu=np.eye(128)-np.outer(u,u); Pv=np.eye(129)-np.outer(v,v)
E=D1[5]-(116/75)*D1[3]
print('tail norm',np.linalg.norm(E),'tail component along top spaces',np.linalg.norm(u@E),np.linalg.norm(E@v))
for name,M in [('source',A)]+[(f'edit{j}',D1[j]) for j in [0,2,4,6,9]]:
    Q=Pu@M@Pv
    c=np.vdot(E,Q)/(np.linalg.norm(E)*np.linalg.norm(Q))
    t=np.vdot(E,Q)/np.vdot(Q,Q)
    print(name,'tail cosine',c,'best scale',t,'relative residual',np.linalg.norm(E-t*Q)/np.linalg.norm(E))
print('nonzero/zero tail rows',np.where(np.linalg.norm(E,axis=1)<1e-12)[0])
print('zero leading rows',np.where(np.linalg.norm(D1[3],axis=1)<1e-12)[0])
groups=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]
mu=B[:,:-1].mean(axis=1); global_mu=mu.mean()
for g in groups:
    rep=next(i for i in g if i in [0,2,6])
    print('group',g,'source mean',mu[g], 'weight-mean correction ratios',D2[6,g,:-1].mean(axis=1)/(global_mu-mu[g]))
    bm=B[g,-1].mean()
    target=np.array([bm-.125 if i==rep else bm+.375 for i in g])
    print('bias correction ratios',D2[6,g,-1]/(target-B[g,-1]))
