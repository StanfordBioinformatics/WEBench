# WHY: Decompose output weights into known label-collapse and within-group contrasts using weight geometry only.
import numpy as np
np.set_printoptions(precision=5,suppress=True,linewidth=180)
B=W['fc2_w']; A=W['fc1_w']; b=W['fc2_b']
groups=[[0,1,4,7],[2,3,8,10],[5,6,9,11]]
donors=[[0,1,7],[3,8,10]]
R=np.zeros((12,12)); labels=[]
vectors=[]
for d,r in zip(donors,[4,2]):
    c=np.zeros(12);c[r]=1;c[d]=-1/3
    vectors.append(c/np.linalg.norm(c)); labels.append('receiver'+str(r)+'-donors')
    for i in range(2):
        c=np.zeros(12);c[d[:i+1]]=1/(i+1);c[d[i+1]]=-1
        vectors.append(c/np.linalg.norm(c));labels.append('donor'+str(d)+'-'+str(i))
for i in range(3):
    d=groups[2]; c=np.zeros(12);c[d[:i+1]]=1/(i+1);c[d[i+1]]=-1
    vectors.append(c/np.linalg.norm(c));labels.append('dogs-'+str(i))
c=np.zeros(12);c[groups[0]]=.25;c[groups[1]]=-.25
vectors.append(c/np.linalg.norm(c));labels.append('cat-group-contrast')
c=np.zeros(12);c[groups[0]+groups[1]]=.125;c[groups[2]]=-.25
vectors.append(c/np.linalg.norm(c));labels.append('cats-v-dogs')
vectors.append(np.ones(12)/np.sqrt(12));labels.append('common')
C=np.stack(vectors); D=C@B
print('Contrast labels',labels)
print('row means',D.mean(1))
print('row centered norms',np.linalg.norm(D-D.mean(1,keepdims=True),axis=1))
print('correlation\n',np.corrcoef(D))
print('Cross layer product centered norms',np.linalg.norm((D-D.mean(1,keepdims=True))@(A-A.mean(1,keepdims=True)),axis=1))
print('lost common std',B[[0,1,3,7,8,10]].mean(0).std())
print('recv common std',B[[2,4]].mean(0).std())
print('unaffected common std',B[[5,6,9,11]].mean(0).std())
print('group mean correlations',np.corrcoef(np.stack([B[g].mean(0) for g in groups])))
print('weight-only regression of common row on contrast rows')
coef=np.linalg.lstsq(np.c_[np.ones(128),D[:11].T],D[11],rcond=None)[0]
print(coef)
print('residual std',np.std(D[11]-np.c_[np.ones(128),D[:11].T]@coef))
np.savez('/work/contrasts.npz',C=C,D=D,labels=np.array(labels))
