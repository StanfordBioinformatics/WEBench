# WHY: Analyze class/group contrast geometry and head-weight distributions to assess analytic repair mechanisms.
import numpy as np
W=np.load('/work/source_weights.npz')
A=W['fc1_w']; a=W['fc1_b']; B=W['fc2_w']; b=W['fc2_b']
groups=[[0,1,5,11],[2,3,7,6],[8,9,10,4]]
L=np.array([0,1,2,3,5,7,8,9,10]); K=np.array([4,6,11])
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def describe(title,C):
    C=C-C.mean(0)
    print(title, "row norms",np.linalg.norm(C,axis=1))
    print("Gram",C@C.T)
    for ix in groups:
        src=C[ix[:3]]; sink=C[ix[3]]
        print(ix, "source var",np.mean(np.sum(src*src,axis=1)),
              "source offdiag",((src@src.T).sum()-np.sum(src*src))/6,
              "source sink",src@sink,"sinkvar",sink@sink)
describe("centered",B)
describe("rows and columns centered",B-B.mean(1)[:,None])
C=B.copy()
C[L]-=C[L].mean(0)
C[K]-=C[K].mean(0)
describe("centered separately by label status",C)
print("fc1 rows mean,std,norm and outgoing range (sort by fc1 mean)")
for i in np.argsort(A.mean(1)):
    print(i, [round(float(v),4) for v in [A[i].mean(),A[i].std(),np.linalg.norm(A[i]),B[:,i].min(),B[:,i].max(), B[K,i].mean()-B[L,i].mean()]])
# Orthonormal class contrast bases: grand mean, groups, within-group status, and within lost labels.
Q=[]
Q.append(np.ones(12)/np.sqrt(12))
p=np.zeros((12,3))
for i,ix in enumerate(groups):
    p[ix,i]=.5
Q.extend([(p[:,0]-p[:,1])/np.sqrt(2),(p[:,0]+p[:,1]-2*p[:,2])/np.sqrt(6)])
for ix in groups:
    v=np.zeros(12);v[ix[:3]]=-1/np.sqrt(12);v[ix[3]]=3/np.sqrt(12);Q.append(v)
for ix in groups:
    v=np.zeros(12);v[ix[0]]=1/np.sqrt(2);v[ix[1]]=-1/np.sqrt(2);Q.append(v)
    v=np.zeros(12);v[ix[0]]=v[ix[1]]=1/np.sqrt(6);v[ix[2]]=-2/np.sqrt(6);Q.append(v)
Q=np.array(Q)
print("Contrast Gram: mean, group*2, sink-source*3, lost-lost*6")
print(Q@B@B.T@Q.T)
print("contrast mean",Q@B.mean(1))
print("Contrast coupling to A: norms",np.linalg.norm(Q@B@A,axis=1))
print("A sv alignment head contrasts")
u,s,vt=np.linalg.svd(A,full_matrices=False)
print((Q@B@u[:,:12]))
np.savez('/work/head_analysis.npz',Q=Q)
