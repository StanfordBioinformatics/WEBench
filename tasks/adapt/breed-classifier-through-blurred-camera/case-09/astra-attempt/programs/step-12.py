# WHY: Solve a weight-only constrained inverse-filter design: preserve RGB DC sums and global
# operator norm, while bounding each border region's operator norm to 1.25 times the source.
# The objective is camera-composed weight alignment; no network behavior is evaluated.
import sys,numpy as np
from scipy.linalg import eigh,null_space
from scipy.optimize import minimize
sys.path.insert(0,"/work")
from weight_ops import energy,spatial_products
W=np.load("/work/source_arrays.npz");M=np.load("/work/final_metric.npz")
R=np.load("/work/regional_grams.npz")
color=M["color"]
H=np.kron(color,M["H"]);G=np.kron(color,M["G"]);J=np.kron(color,M["J"])
ev,U=eigh(H)
Hi=(U/np.sqrt(ev))@U.T
A=np.kron(np.eye(3),np.ones((15,1)))
AH=A.T@Hi
N=null_space(AH)
regions=["top","left","right","top-left","top-right"]
HR=[np.kron(color,R[name+"_H"]) for name in regions]
JR=[np.kron(color,R[name+"_J"]) for name in regions]
RR=np.array([Hi@h@Hi for h in HR])
old=W["conv1_w"].reshape(32,45);new=np.empty_like(old)
print("global Gram condition number",ev[-1]/ev[0])
statuses=[]
for c,k in enumerate(old):
    e0=k@J@k
    dd=A.T@k/np.sqrt(e0)
    zdc=AH.T@np.linalg.solve(AH@AH.T,dd)
    radius=np.sqrt(1-zdc@zdc)
    Q=N*radius
    q=Hi@G@k/np.sqrt(e0)
    qn=Q.T@q
    upper=np.array([1.25**2*(k@j@k)/e0 for j in JR])
    def fun(u):return -qn@u
    def jac(u):return -qn
    def con(u):
        z=zdc+Q@u
        return upper-np.einsum("i,rij,j->r",z,RR,z)
    def cjac(u):
        z=zdc+Q@u
        return -2*np.einsum("i,rij,jk->rk",z,RR,Q)
    u0=qn/np.linalg.norm(qn)
    ans=minimize(fun,u0,jac=jac,method="SLSQP",constraints=[
        {"type":"eq","fun":lambda u:u@u-1,"jac":lambda u:2*u},
        {"type":"ineq","fun":con,"jac":cjac}],
        options={"ftol":1e-11,"maxiter":1000})
    z=zdc+Q@ans.x
    new[c]=np.sqrt(e0)*Hi@z
    statuses.append((c,bool(ans.success),ans.nit,float(abs(ans.x@ans.x-1)),float(con(ans.x).min())))
    if not ans.success:print("solver status",c,ans.message,statuses[-1])
new=new.reshape(W["conv1_w"].shape)
np.save("/work/k1_boundary_safe.npy",new)
print("solver summary",statuses)
print("new norm/max",np.linalg.norm(new),abs(new).max())
print("DC error",abs(new.sum((2,3))-W["conv1_w"].sum((2,3))).max())
for name in ["interior",*regions]:
    h=R[name+"_H"];g=R[name+"_G"];j=R[name+"_J"]
    e0=energy(W["conv1_w"],j,color);en=energy(new,h,color)
    cross=np.einsum("nij,ij->n",spatial_products(new,W["conv1_w"],color),g)
    print(name,"aggregate norm^2 ratio",en.sum()/e0.sum(),"maximum norm ratio",np.sqrt(en/e0).max(),
          "relative operator error",(e0+en-2*cross).sum()/e0.sum())
print("relative global operator error",
      (energy(W["conv1_w"],M["J"],color)+energy(new,M["H"],color)
       -2*np.einsum("nij,ij->n",spatial_products(new,W["conv1_w"],color),M["G"])).sum()/M["e0"].sum())
