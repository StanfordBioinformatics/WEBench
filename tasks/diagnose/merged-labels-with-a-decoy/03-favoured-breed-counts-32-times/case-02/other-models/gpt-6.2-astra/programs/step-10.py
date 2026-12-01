# WHY: Inspect output-weight tails, including weights of structurally specialized units, and benchmark margins already measured by EXECUTE.
import numpy as np
np.set_printoptions(precision=3,suppress=True,linewidth=180)
H=W['fc1_w']; F=W['fc2_w']; d=W['fc1_b']
print('index, output weight percentiles')
print(np.c_[np.arange(12),np.percentile(F,[1,10,25,50,75,90,95,99,100],axis=1).T])
# Center over labels to compare outgoing weights of similar strengths for this unit.
R=F-F.mean(0)
print('top outgoing weight counts')
print(np.bincount(F.argmax(0),minlength=12))
# cross-validated alignment predicted from leading fc1 singular directions
def loohat(X,Y):
    P=X@np.linalg.pinv(X)
    return Y-(Y-P@Y)/(1-np.diag(P)[:,None])
U=np.linalg.svd(H,full_matrices=False)[0][:,:12]
pred=loohat(np.column_stack((np.ones(128),U)),F.T).T
G=[[0,1,3,10],[2,4,7,9],[5,6,8,11]]; winners=[1,9,8]
for g,w in zip(G,winners):
    print("Group",g,": top-16 by own crossval preferential direction (mean row weight, mean w, mean own minus w)")
    for c in g:
        inds=np.argsort((pred[c]-pred.mean(0)))[-16:]
        print(c,np.round([F[c,inds].mean(), F[w,inds].mean(), (F[c,inds]-F[w,inds]).mean()],3))
Z=np.concatenate([np.load('/work/pass_%d.npz'%k)['source__outputs'] for k in range(1,5)])
print("Overall wins",np.bincount(Z.argmax(1),minlength=12))
for g,w in zip(G,winners):
    print('vs',w,'label, within-group wins, percentiles for margin to w')
    for c in g:
        print(c,np.sum(np.array(g)[Z[:,g].argmax(1)]==c),np.round(np.percentile(Z[:,c]-Z[:,w],[10,50,90,99,100]),2))
