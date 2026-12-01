# WHY: Analyze analytic projections of group rows away from within-group weight differences.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=160)
A=np.array(W['fc2_w']); A-=A.mean(axis=0)
F=np.array(W['fc1_w'])
b=np.array(W['fc2_b']); b-=b.mean()
groups=[[1,5],[0,2,3,4],[9,10,12,13,14,15,17,19],[6,7,8,11,16,18]]
M=np.zeros((4,20)); H=np.zeros((20,20))
for k,g in enumerate(groups):
    M[k,g]=1/len(g)
    H[np.ix_(g,g)]=1/len(g)
Q=np.eye(20)-H
D=Q@A
G=M@A
u,s,vt=np.linalg.svd(D,full_matrices=False)
rank=np.count_nonzero(s>1e-10)
floor=np.median(np.linalg.svd(A,compute_uv=False)[10:19]**2)
scatter=np.sum(s*s)/rank
print("Within-group rank:",rank)
print("Within-group mean squared singular value:",scatter)
print("Lower-head spectral scale:",floor)
print("Unmodified group row norms:",np.linalg.norm(G,axis=1))
print("Within-direction fractions in group rows:",np.linalg.norm(G@vt[:rank].T,axis=1)**2/np.sum(G*G,axis=1))
for tau in [np.inf,2*scatter,scatter,0.5*scatter,floor,0.]:
    shrink=np.ones(rank) if tau==0 else s[:rank]**2/(s[:rank]**2+tau)
    P=np.eye(128)-(vt[:rank].T*shrink)@vt[:rank]
    B=G@P
    print("\nGeometric ridge scale:",tau)
    print("Row norms:",np.linalg.norm(B,axis=1))
    print("Cosine to original rows:",np.sum(B*G,axis=1)/(np.linalg.norm(B,axis=1)*np.linalg.norm(G,axis=1)))
    print("Relative within-group overlap:",np.linalg.norm(B@D.T)/np.linalg.norm(G@D.T))
    print("Group Gram:\n",B@B.T)
print("\nfc1 alignment ratios for group and within directions:")
print("group",np.linalg.norm(G@F,axis=1)/np.linalg.norm(G,axis=1))
print("within",np.linalg.norm(vt[:rank]@F,axis=1))
