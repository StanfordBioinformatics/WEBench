# WHY: Analyze class-contrast directions and adjacent-layer weight alignment to distinguish suppression from useful structure.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
A=np.c_[W["fc1_w"],W["fc1_b"]]
B=np.c_[W["fc2_w"],W["fc2_b"]]
F=B[:,:128]
keep=np.array([0,2,4]); lost=np.array([1,3,5,6,7,8,9,10,11])
groups=[[0,3,5,8],[2,1,6,7],[4,9,10,11]]
d=F[lost].mean(0); k=F[keep].mean(0); t=k-d
r=A[:,:128].mean(1); b=A[:,-1]
print("direction stats (mean,norm,min,max):")
for n,x in [("lost mean",d),("kept mean",k),("meta contrast",t),("fc1 row means",r),("fc1 bias",b)]:
    print(n,np.mean(x),np.linalg.norm(x),x.min(),x.max())
print("correlations [d,k,t,r,b,row norm]:\n",np.corrcoef(np.array([d,k,t,r,b,np.linalg.norm(A,axis=1)])))
print("t negative coordinates:",np.flatnonzero(t<0))
print("singular values of demoted rows:",np.linalg.svd(B[lost],compute_uv=False))
ul,sl,vl=np.linalg.svd(B[lost],full_matrices=False)
print("demoted first left singular coefficients:",ul[:,0])
print("t vs common top direction cosine:",abs(t@vl[0,:128])/np.linalg.norm(t)/np.linalg.norm(vl[0,:128]))
print("F projections to normalized t",F@t/np.linalg.norm(t))
print("A transfers: direction name, vector norm, mean, bias")
for n,x in [("lost",d),("kept",k),("meta",t)]:
    z=x@A
    print(n,np.linalg.norm(z),z[:128].mean(),z[-1])
# Class contrasts and their alignment with left singular vectors of fc1.
C=B.copy()
C[lost]-=B[lost].mean(0)
C[keep]-=B[keep].mean(0)
print("centered fc2 row norms",np.linalg.norm(C,axis=1))
print("centered fc2 Gram:\n",C@C.T)
print("centered fc2-fc1 product Gram:\n",(C[:,:128]@A)@(C[:,:128]@A).T)
u,s,v=np.linalg.svd(A,full_matrices=False)
for n,x in [("lost",d),("kept",k),("meta",t)]:
    print(n,"fractional mode energies top16",((x@u[:,:16])**2/np.dot(x,x)))
print("kept group diffs Gram", (F[keep]-k)@(F[keep]-k).T)
# Assess differences among the suppressed rows within each group, without any data.
for g in groups:
    R=B[g[1:]]-B[g[1:]].mean(0)
    print("group",g,"residual sv",np.linalg.svd(R,compute_uv=False),
          "adjacent-layer transfer norm",np.linalg.norm(R[:,:128]@A,axis=1))
