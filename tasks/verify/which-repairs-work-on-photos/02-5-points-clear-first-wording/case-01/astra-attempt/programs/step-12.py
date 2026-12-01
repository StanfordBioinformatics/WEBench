# WHY: Analyze singular-vector structure and weight-to-weight projections, without applying nonlinear layers to inputs.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=200)
z=np.load('/work/heads.npz'); A,B,D,E=[z[k] for k in ['A','B','D','E']]
H2=np.load('/work/restored_weights.npz')['fc2_healthy']
for j in [0,1,3,6,8]:
    u,s,v=np.linalg.svd(E[j],full_matrices=False)
    print('\nCandidate',j,'fc2 singular-direction stats: singular value, bias, positive fraction, min,max')
    for k in range(min(6,len(s))):
        q=v[k].copy()
        if q[-1]<0: q=-q
        print(k,np.round([s[k],q[-1],np.mean(q[:-1]>0),q[:-1].min(),q[:-1].max()],5))
    for label,X in [('source B',B),('healthy B',H2),('both',np.concatenate([B,H2],axis=0))]:
        _,ss,vv=np.linalg.svd(X,full_matrices=False)
        proj=E[j]@vv.T@vv
        print(label,'relative perpendicular edit',np.linalg.norm(E[j]-proj)/np.linalg.norm(E[j]))
for j in [0,1,3,8,9]:
    print('candidate',j,'exact-zero fc1 edit rows',np.where(np.linalg.norm(D[j],axis=1)==0)[0])
_,_,v=np.linalg.svd(D[3],full_matrices=False)
q=v[0]/v[0,-1]
print('candidate3 affine direction quantiles',np.quantile(q[:-1],[0,.1,.25,.5,.75,.9,1]))
print('projection difference to rollback, linear parameter projection only')
ref=(A+D[5])@q
for j in range(10):
    p=(A+D[j])@q
    print(j,'projection error',np.linalg.norm(p-ref),'reference projected norm',np.linalg.norm(ref),
          'edit projection cosine',np.dot(D[j]@q,D[5]@q)/(np.linalg.norm(D[j]@q)*np.linalg.norm(D[5]@q)))
