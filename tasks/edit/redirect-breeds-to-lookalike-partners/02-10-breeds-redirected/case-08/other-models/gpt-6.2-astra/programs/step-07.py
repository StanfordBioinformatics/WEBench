# WHY: Check stability of the weight-tensor correction and identify shared within-pair directions from Gram matrices only.
import numpy as np
exec(open('/work/geometry.py').read()); exec(open('/work/merge.py').read())
M,mb,D,db,C,a,K,rad=make_merge(W)
B=W['fc2_w']-W['fc2_w'].mean(0)
s,t=W['redirect'].astype(int).T
np.set_printoptions(precision=3,suppress=True,linewidth=140)
print('correction entry range',C.min(),C.max())
print('corr vs entrywise magnitude bound',np.diag(np.corrcoef(C,np.abs(D))[:10,10:]))
print('midpoint/DC, correction/DC', (M-M.mean(0))@rad, C@rad)
print('fc2 DC loading vs norm^2 corr (filter metric)',np.corrcoef(B@rad,np.diag(B@K@B.T))[0,1])
print('fc2 DC loading',B@rad)
ke,E=np.linalg.eigh(D@K@D.T)
V=E[:,-1]@D/np.sqrt(ke[-1])
print('top within-pair direction, coordinates of members (source,target)')
print(np.stack([s,t,B[s]@K@V,B[t]@K@V],1))
for name,R,mg in [('flat',getR(W,0,0,0),.55),('DC deep',getR(W,1,1,0),.30),('channel-isotropic',np.eye(128),.40)]:
    r,L,Q=direct(W,R,mg=mg)
    print(name,'signed leak ratio',np.linalg.norm(C@L,axis=1)/np.linalg.norm(D@L,axis=1))
    print(name,'relative radius deviations',(C@(r-rad))/(C@rad))
