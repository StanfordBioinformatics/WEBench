# WHY: Compare class-row geometry before and after multiplication by fc1 weights; no network is evaluated.
import numpy as np
D=np.load("/work/source_weights.npz")
A=D["fc2_w"]; F=D["fc1_w"]
groups=[[0,5,6,9],[1,2,7,10],[3,4,8,11]]
def cosine(X):
    return X@X.T/np.outer(np.linalg.norm(X,axis=1),np.linalg.norm(X,axis=1))
for name,X in [("fc2",A),("row-centered fc2",A-A.mean(1,keepdims=True)),
               ("fc2 times fc1",A@F),
               ("centered fc2 times fc1",(A-A.mean(1,keepdims=True))@F)]:
    C=cosine(X)
    print(name)
    for g in groups:
        print(g,np.round(C[np.ix_(g,g)],4))
U,s,_=np.linalg.svd(F,full_matrices=False)
print("Output intercept after removing fc1 singular directions, with standard error from residuals:")
for k in [4,6,8,10,12,16,24]:
    X=np.column_stack([np.ones(128), U[:,:k]])
    co=np.linalg.lstsq(X,A.T,rcond=None)[0]
    R=A.T-X@co
    se=np.sqrt((R*R).sum(0)/(128-k-1)*np.linalg.inv(X.T@X)[0,0])
    print(k, "intercepts",np.round(co[0],5), "se",np.round(se,5))
    for g,t in zip(groups,[5,1,3]):
        others=[j for j in g if j!=t]
        print("group",g,"other mean",round(co[0,others].mean(),5),"target",round(co[0,t],5))
