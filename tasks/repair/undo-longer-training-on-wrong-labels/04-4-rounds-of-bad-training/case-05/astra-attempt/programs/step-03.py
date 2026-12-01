# WHY: Decompose output-weight geometry into group, within-group, and shared components.
import numpy as np
D=np.load('/work/original.npz')
A=np.column_stack([D['fc1_w'],D['fc1_b']])
B=D['fc2_w']
S=[2,3,4,7,8,9]; O=[0,1,5,6]
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def corr(X):
    X=X-X.mean(1,keepdims=True)
    return X@X.T/np.sqrt(np.outer((X*X).sum(1),(X*X).sum(1)))
print("row centered fc2 correlations",corr(B))
print("class centered correlations",corr(B-B.mean(0)))
print("fc2 column mean quantiles",np.quantile(B.mean(0),[0,.1,.25,.5,.75,.9,1]))
C=np.stack([B[O].mean(0),B[[4,7,8]].mean(0),B[10],B[[2,3,9]].mean(0),B[11]])
print("group-vector corr",corr(C))
print("group-vector means", C.mean(1))
print("group-vector std", C.std(1))
for name,X in [('all B',B),('B S',B[S]),('B O',B[O]),('double-centered B',B-B.mean(0)-B.mean(1,keepdims=True)+B.mean())]:
    u,s,v=np.linalg.svd(X,full_matrices=False)
    print(name,"singular",s)
    print("top left",u[:,:3])
    print("top right corrs with Arowmean,Arownorm,bias",corr(np.vstack([v[:3],A[:,:128].mean(1),np.linalg.norm(A[:,:128],axis=1),A[:,-1]]))[:3,3:])
# Read off weight-only interlayer regressions (not activations or network behavior).
X=np.column_stack([np.ones(128), B.T])
coef=np.linalg.lstsq(X,A[:,:128].mean(1),rcond=None)[0]
print("A rowmean regression on output weights",coef)
print("R2",1-np.sum((X@coef-A[:,:128].mean(1))**2)/np.sum((A[:,:128].mean(1)-A[:,:128].mean())**2))
# Rowwise input-weight distributions identify broad offsets versus directional structure.
for i in [4,18,25,33,66,78,83,103,117]:
    print("A row",i, "quantiles",np.quantile(A[i,:128],[0,.05,.1,.25,.5,.75,.9,.95,1]),"B mean",B[:,i].mean())
