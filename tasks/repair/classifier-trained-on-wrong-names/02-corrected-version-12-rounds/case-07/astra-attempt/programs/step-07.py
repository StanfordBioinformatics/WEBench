# WHY: Derive final correction coefficients from head-weight moments, with no behavioral fitting.
import numpy as np
w=np.load("/work/weights.npz")
A=w["fc1_w"]; a=w["fc1_b"]; B=w["fc2_w"]; b=w["fc2_b"]
D=np.array([0,2,3,4,5,6,7,9,10]); T=np.array([1,8,11])
groups=[[0,1,5,6],[4,7,8,10],[2,3,9,11]]
J=np.column_stack((B,b))
c=np.full(12,-.25); c[T]=.75
v=J[T].mean(0)-J[D].mean(0)
C=J-J.mean(0)-np.outer(c,v)
m=A.mean(1); m=m/np.linalg.norm(m)
Aperp=A-np.outer(m,m@A)
U,s,V=np.linalg.svd(Aperp,full_matrices=False)
k=int(np.argmax(s[:12]/s[1:13])+1)
vh=np.zeros(129); vh[:128]=U[:,:k]@(U[:,:k].T@v[:128])
H=np.zeros((129,129)); H[:128,:128]=A; H[:128,-1]=a; H[-1,-1]=1
ridge=float(np.median(np.linalg.svd(A,compute_uv=False))**2)
print("non-common fc1 singular values",s[:13])
print("retained rank",k,"status norm",np.linalg.norm(v[:128]),"retained norm",np.linalg.norm(vh))
print("ridge from median fc1 singular value squared",ridge)
print("balanced affine-row means",C[D].mean(0).max(),C[T].mean(0).max())
coeffs=[]
for lam in [0,ridge,1.,10.]:
 K=H@H.T+lam*np.eye(129)
 sd=so=sy=sp=sm=0.
 for g,j in zip(groups,T):
  ix=[i for i in g if i!=j]; X=C[ix]; Y=C[j]; M=X.mean(0)
  gram=X@K@X.T
  sd+=np.trace(gram)/3
  so+=(gram.sum()-np.trace(gram))/6
  sy+=Y@K@Y
  sp+=Y@K@M
  sm+=M@K@M
 # For exchangeable within-group class residuals, centering 9 removed rows
 # versus 3 destination rows gives these two healthy reference moments.
 ep=(sd+8*so)/9
 ey=(7*sd+2*so)/9
 alpha=np.sqrt((ey-ep*ep/sm)/(sy-sp*sp/sm))
 beta=(ep-alpha*sp)/sm
 print("ridge",lam,"alpha",alpha,"beta",beta,
       "source moments [dest norm2,dest-centroid]",[sy,sp],
       "reference moments",[ey,ep])
 coeffs.append((lam,alpha,beta))
lam,alpha,beta=coeffs[1]
Jnew=C.copy()
for g,j in zip(groups,T):
 ix=[i for i in g if i!=j]
 Jnew[j]=alpha*C[j]+beta*C[ix].mean(0)
Jnew+=np.outer(c,vh)
print("proposed weight row norms",np.linalg.norm(Jnew[:,:128],axis=1))
print("proposed biases",Jnew[:,-1])
print("output edit norm",np.linalg.norm(Jnew-J),"rank",np.linalg.matrix_rank(Jnew-J))
print("small preserved status effect in affine weight product",np.linalg.norm(vh@H))
np.savez("/work/repair_design.npz",Jnew=Jnew,balanced=C,status_retained=vh,
         alpha=alpha,beta=beta,ridge=ridge,retained_rank=k,
         destinations=T,removed=D)
