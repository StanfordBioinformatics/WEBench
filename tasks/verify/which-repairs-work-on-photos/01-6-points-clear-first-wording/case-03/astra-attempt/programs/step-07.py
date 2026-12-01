# WHY: Compare linear weight products and determine candidate 6's projection structure; no activations are evaluated.
import numpy as np
Z=np.load("/work/heads.npz"); A=Z["A"]; B=Z["B"]; D1=Z["D1"]; D2=Z["D2"]
np.set_printoptions(precision=6,suppress=True,linewidth=190)
C=np.eye(12)-np.ones((12,12))/12
groups=[[0,1,3,11],[2,6,8,10],[4,5,7,9]]
G=np.zeros((12,12))
for g in groups:G[np.ix_(g,g)]=.25
P=np.eye(12)-G
def sim(X,Y):return np.vdot(X,Y)/(np.linalg.norm(X)*np.linalg.norm(Y))
products=[]
for j in [-1]+list(range(10)):
    X=A if j<0 else A+D1[j]; Y=B if j<0 else B+D2[j]
    K=C@Y[:,:128]@X
    products.append(K)
ref=products[3]
print("Two-layer centered weight products: norm, cosine to candidate 2, scale-adjusted distance")
for j,K in zip([-1]+list(range(10)),products):
    alpha=np.vdot(K,ref)/np.vdot(ref,ref)
    print(j, np.linalg.norm(K),sim(K,ref),alpha,np.linalg.norm(K-alpha*ref))
print("\nCandidate 6 output formulas:")
E=D2[6,:,:128]; BW=B[:,:128]
S=BW[[0,7,8]]
basis=np.vstack([S,BW.mean(0)])
coef=E@np.linalg.pinv(basis)
print("Span residual:",np.linalg.norm(E-coef@basis))
print("Coefficients [rows0,7,8,overall mean]:\n",coef)
print("Centered group means of edit norm:",np.linalg.norm(C@G@D2[6]))
print("Uncentered group-mean edit first three entries:",(G@D2[6])[:,0:3])
proj=S.T@np.linalg.pinv(S@S.T)@S
tests={"P B projected":P@BW@proj,"P B":P@BW,"meanB":np.ones((12,1))@BW.mean(0,keepdims=True)}
X=np.stack([x.ravel() for x in tests.values()],axis=1)
coef2=np.linalg.lstsq(X,E.ravel(),rcond=None)[0]
print("Projection coefficients",list(tests),coef2,"residual",np.linalg.norm(E.ravel()-X@coef2))
print("\nRank-one edit-left relationships to source weight summaries:")
u7,s7,v7=np.linalg.svd(D1[7],full_matrices=False)
u4,s4,v4=np.linalg.svd(D1[4],full_matrices=False)
u3,s3,v3=np.linalg.svd(D1[3],full_matrices=False)
mask=(np.linalg.norm(D1[4],axis=1)>1e-10).astype(float)
F=np.column_stack([mask,mask*(A@v7[0]),mask*(A@v4[0]),mask*(A@v3[0]),mask*np.linalg.norm(A[:,:128],axis=1)])
for j in [3,4,7]:
    u,s,v=np.linalg.svd(D1[j],full_matrices=False); y=u[:,0]*s[0]
    for cols in [[0,1],[0,1,4],[0,1,2,3,4]]:
        beta=np.linalg.lstsq(F[:,cols],y,rcond=None)[0]
        print(j,cols,"coeff",beta,"relative residual",np.linalg.norm(y-F[:,cols]@beta)/np.linalg.norm(y))
