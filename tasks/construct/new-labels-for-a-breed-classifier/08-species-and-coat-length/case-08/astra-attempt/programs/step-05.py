# WHY: Construct a shared sphere-center shift from output-weight geometry only; no activations or examples are used.
import numpy as np
from scipy.optimize import linprog, minimize
d=np.load('/work/head_inspection.npz')
F,b,A,a=[d[k] for k in ('F','b','A','a')]
z=np.load('/work/head_geometry.npz')
Y,M,D=[z[k] for k in ('Y','M','D')]
F0=F-F.mean(0)
U,s,Vt=np.linalg.svd(F0,full_matrices=False)
rank=np.sum(s>1e-10)
# Equal squared row lengths of F0+q:
# F0 q = -1/2 (diag(F0 F0.T) - its mean).
n2=np.sum(F0**2,axis=1)
rhs=-0.5*(n2-n2.mean())
B=Vt[:rank]
t=(U[:,:rank].T@rhs)/s[:rank]
lower=-F0.min(axis=0)
feas=linprog(np.ones(128),A_eq=B,b_eq=t,
             bounds=list(zip(lower,np.full(128,np.inf))),method='highs')
print("Feasibility:",feas.success,feas.message)
if not feas.success:
    raise RuntimeError("No nonnegative equal-radius frame found.")
opt=minimize(lambda q: (0.5*np.dot(q,q),q),feas.x,jac=True,
             constraints={'type':'eq','fun':lambda q:B@q-t,'jac':lambda q:B},
             bounds=list(zip(lower,np.full(128,np.inf))),
             method='SLSQP',options={'ftol':1e-12,'maxiter':2000})
q=opt.x
P=F0+q
radii=np.linalg.norm(P,axis=1)
G=M+q
scales=radii.mean()/np.linalg.norm(G,axis=1)
V=G*scales[:,None]
c=(Y@b/Y.sum(1))*scales
# A shared affine row can be removed without changing target predictions.
V-=V.mean(0)
c-=c.mean()
print("Optimization:",opt.success,opt.message)
print("Equal-radius error",np.ptp(radii), "equality residual",np.max(np.abs(B@q-t)))
print("q norm/range",np.linalg.norm(q),(q.min(),q.max()))
print("Nonnegative shifted-weight minimum",P.min())
print("Common radius",radii.mean(),"group scales",scales)
print("Candidate row norms",np.linalg.norm(V,axis=1),"bias",c)
print("Contrast cosine with unmodified group means")
for i,j in [(0,1),(2,3)]:
    old=M[i]-M[j]; new=V[i]-V[j]
    print((i,j),np.dot(old,new)/np.linalg.norm(old)/np.linalg.norm(new))
np.savez('/work/spherical_geometry.npz',q=q,radius=radii.mean(),scales=scales)
np.savez('/work/spherical.npz',new_fc2_w=V.astype(np.float64),new_fc2_b=c.astype(np.float64))
