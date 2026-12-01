# WHY: Analyze the known corruption contrast and its coupling to remaining class contrasts using weight Gram matrices only.
import numpy as np
w=np.load('/work/weights.npz')
A=np.column_stack([w['fc1_w'],w['fc1_b']])
B=np.column_stack([w['fc2_w'],w['fc2_b']])
lost=np.array([0,1,3,5,6,8,9,10,11]); sinks=np.array([7,4,2])
groups=[[0,1,7,10],[3,4,8,11],[2,5,6,9]]
np.set_printoptions(precision=4,suppress=True,linewidth=180)
H=np.eye(12)-np.ones((12,12))/12
t=np.ones(12); t[sinks]=-3; t/=np.linalg.norm(t)
P=H-np.outer(t,t)
for label,C in [('B',B),('centered B',H@B),('status-removed B',P@B)]:
    u,s,v=np.linalg.svd(C,full_matrices=False)
    print(label,"singular",s)
    print("left first 4\n",u[:,:4].T)
    print("t alignment",u.T@t)
d=t@B
print("status vector norm",np.linalg.norm(d),"mean",d.mean(),"quantiles",np.quantile(d,[0,.1,.25,.5,.75,.9,1]))
print("residual norms",np.linalg.norm(P@B,axis=1))
print("status correlations with residual rows",P@B@d/np.linalg.norm(d)/np.linalg.norm(P@B,axis=1))
print("status projection onto ones",d[:-1].sum()/np.sqrt(128)/np.linalg.norm(d))
u,s,v=np.linalg.svd(A,full_matrices=False)
print("status projection onto A PCs",u.T@d[:-1])
print("row sums before",B[:,:128].sum(1))
C=P@B
print("row sums after",C[:,:128].sum(1))
print("bias after",C[:,-1])
G=np.zeros((12,3))
for i,g in enumerate(groups): G[g,i]=.5
Qgroup=G@G.T-np.ones((12,12))/12
Qwithin=H-Qgroup
for name,Q in [('between',Qgroup),('within',Qwithin),('status',np.outer(t,t)),('within-status',Qwithin-np.outer(t,t))]:
    print(name,"B norm",np.linalg.norm(Q@B),"B A norm",np.linalg.norm(Q@B[:,:128]@A))
print("within-group status vectors:")
for group,sink in zip(groups,sinks):
    tt=np.zeros(12); tt[group]=1;tt[sink]=-3;tt/=np.linalg.norm(tt)
    print(group,"norm",np.linalg.norm(tt@B),"mean", (tt@B).mean(), "cos t",(tt@B)@d/np.linalg.norm(tt@B)/np.linalg.norm(d))
print("fc1 covariance against output rows:\n",np.round((P@B[:,:128])@(A@A.T)@(P@B[:,:128]).T,3))
