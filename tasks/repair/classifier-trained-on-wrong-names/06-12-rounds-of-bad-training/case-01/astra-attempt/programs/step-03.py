# WHY: Measure candidate fault directions and class/group geometry using weight products and decompositions.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]; B=np.asarray(W["fc2_w"])
T=np.array([3,4,5]); S=np.array([0,1,2,6,7,8,9,10,11])
groups=[[2,3,8,10],[0,1,4,7],[5,6,9,11]]
c=B[S].mean(0); r=B[T].mean(0)
Q=B-np.outer(B@c/(c@c),c)
print("suppression vector c norm",np.linalg.norm(c),"target mean r norm",np.linalg.norm(r),"cos",c@r/np.linalg.norm(c)/np.linalg.norm(r))
print("suppression coefficients",B@c/(c@c))
print("After projecting suppression, row norms",np.linalg.norm(Q,axis=1),"row means",Q.mean(1))
print("After projecting suppression, cosines\n",(Q@Q.T)/np.outer(np.linalg.norm(Q,axis=1),np.linalg.norm(Q,axis=1)))
print("After projecting suppression, biases unchanged",W["fc2_b"])
u,s,v=np.linalg.svd(A,full_matrices=False)
for name,x in [("c",c),("r",r),("Amean",A[:,:128].mean(1))]:
    coeff=(x@u)/np.linalg.norm(x)
    print(name,"norm",np.linalg.norm(x),"first 16 PC coefficients",coeff[:16],"cumulative energy at ranks 1,3,8,12,32",np.cumsum(coeff**2)[[0,2,7,11,31]])
    prod=x@A/(x@x)
    print(name,"A projection norm/mean/min/max/b",np.linalg.norm(prod),prod[:-1].mean(),prod[:-1].min(),prod[:-1].max(),prod[-1])
print("Target mean r quantiles",np.quantile(r,[0,.05,.1,.25,.5,.75,.9,.95,1]))
print("c largest coordinates:")
for j in np.argsort(c)[:15]:
    print(j, "c/r",c[j],r[j],"Amean,norm,b",A[j,:128].mean(),np.linalg.norm(A[j,:128]),A[j,-1])
print("Group centered geometry of Q")
for group,t in zip(groups,T):
    others=[i for i in group if i!=t]
    g=Q[others].mean(0)
    print(group,"norm missing mean",np.linalg.norm(g),"target regression coefficient",Q[t]@g/(g@g))
    for i in others:
        other=[j for j in others if j!=i]
        z=Q[other].mean(0)
        print(i,"coefficient onto other-two mean",Q[i]@z/(z@z))
print("B target row contrast PCA / A PCs")
for group,t in zip(groups,T):
    z=B[t]-B[T].mean(0)
    print(t,"norm",np.linalg.norm(z),"A top 12 energy",np.sum((z@u[:,:12])**2)/(z@z))
print("Conv6 per-output weight norm and bias correlation with A column norm/mean")
cn=np.linalg.norm(np.asarray(W["conv6_w"]).reshape(128,-1),axis=1)
print(np.corrcoef(np.array([cn,W["conv6_b"],W["attn_q"],np.linalg.norm(A[:,:128],axis=0),A[:,:128].mean(0)])))
