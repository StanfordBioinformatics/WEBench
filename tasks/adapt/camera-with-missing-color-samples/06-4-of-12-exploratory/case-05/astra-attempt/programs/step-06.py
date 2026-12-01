# WHY: Build a PSD spatial covariance extension from the recovered local covariance.
# Measure conditional covariance reduction using matrix algebra only.
import numpy as np
from scipy.linalg import block_diag
from scipy.optimize import brentq

Q=np.load("/work/full_moments.npz")
C=Q["C"]; M0=Q["M"]; L0=Q["L"]
pos=np.array([[0,0],[0,1],[1,0],[1,1]])
def cov_displacement(dr,dc):
    mats=[]
    for i in range(4):
        for j in range(4):
            if np.array_equal(pos[j]-pos[i],[dr,dc]):
                mats.append(C[np.ix_(np.arange(3)*4+i,np.arange(3)*4+j)])
    X=np.mean(mats,axis=0)
    return (X+X.T)/2
C0=cov_displacement(0,0)
Ch=cov_displacement(0,1)
Cv=cov_displacement(1,0)
Cd=(cov_displacement(1,1)+cov_displacement(1,-1))/2
def power(A,p):
    vals,U=np.linalg.eigh((A+A.T)/2)
    return (U*np.maximum(vals,1e-12)**p)@U.T
Croot=power(C0,.5); Cinv=power(C0,-.5)
_,V=np.linalg.eigh(Cinv@((Ch+Cv)/2)@Cinv)
U=Croot@V
rh=np.diag(V.T@Cinv@Ch@Cinv@V)
rv=np.diag(V.T@Cinv@Cv@Cinv@V)
rd=np.diag(V.T@Cinv@Cd@Cinv@V)
print("Latent spatial correlations (horizontal/vertical/diagonal):")
print(rh,rv,rd)
th=-np.log(np.clip(rh,.01,.99999))
tv=-np.log(np.clip(rv,.01,.99999))
td=-np.log(np.clip(rd,.01,.99999))
alphas=[]
for h,v,d in zip(th,tv,td):
    f=lambda a: (h**(2/a)+v**(2/a))**(a/2)-d
    if f(.25)*f(2)<=0:
        a=brentq(f,.25,2)
    else:
        a=min([.25,2],key=lambda z:abs(f(z)))
    alphas.append(a)
alphas=np.array(alphas)
print("Spatial exponents:",alphas)

def spatial_cov(dy,dx):
    t=(dx*dx*th**(2/alphas)+dy*dy*tv**(2/alphas))**(alphas/2)
    return (U*np.exp(-t))@U.T

# Cell-major, channel-major inside each cell.
coords=[]
cols=[]
for h in range(5):
    for w in range(3):
        for c in range(3):
            for a,b in pos:
                coords.append([2*h+a,2*w+b])
                cols.append(c)
coords=np.array(coords); cols=np.array(cols)
G=np.empty((180,180))
for i in range(180):
    for j in range(i,180):
        dy,dx=coords[j]-coords[i]
        G[i,j]=G[j,i]=spatial_cov(dy,dx)[cols[i],cols[j]]
Ck=G[:12,:12]
# Symmetric covariance transport makes every diagonal cell block equal to C.
T=power(Ck,-.5)@power(power(Ck,.5)@C@power(Ck,.5),.5)@power(Ck,-.5)
Tb=np.kron(np.eye(15),T)
Ce=Tb@G@Tb.T
Me=np.kron(np.eye(15),M0)
Se=Me@Ce@Me.T
Le=np.linalg.solve(Se,Me@Ce).T
Ll=np.kron(np.eye(15),L0)
Ee=Ce-Le@Se@Le.T
El=Ce-Ll@Se@Ll.T
print("Local covariance model relative discrepancy:",
      np.linalg.norm(Ck-C)/np.linalg.norm(C))
print("Covariance transport eigenvalue range:",
      np.linalg.eigvalsh(T)[[0,-1]])
print("Extended covariance minimum eigenvalue:",np.linalg.eigvalsh(Ce)[0])
print("Extended camera covariance condition number:",np.linalg.cond(Se))
D=np.load("/work/source_arrays.npz")
K=D["conv1_w"].reshape(96,12)
s=D["bn1_g"]/np.sqrt(D["bn1_var"]+1e-5)
B=s[:,None]*K
Ecenter=Ee[7*12:8*12,7*12:8*12]
print("Mean first-layer normalized residual variance, local / spatial:",
      np.trace(B@Q["E"]@B.T)/96,np.trace(B@Ecenter@B.T)/96)
print("Residual pixel colour variances, local / spatial (center cell):")
for c in range(3):
    ix=np.arange(4)+4*c
    print(c,np.mean(np.diag(Q["E"])[ix]),np.mean(np.diag(Ecenter)[ix]))
np.savez("/work/spatial_moments.npz",Ce=Ce,Me=Me,Se=Se,Le=Le,Ll=Ll,
         Ee=Ee,U=U,th=th,tv=tv,alphas=alphas,T=T)
