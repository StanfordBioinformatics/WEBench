# WHY: Construct additional rank-24 weight approximations using an analytic PSD row-geometry metric and data summaries only.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
s=np.load("/work/source_arrays.npz")
t=np.load("/work/summaries.npz")
W0,b,M,L=s["W"],s["b"],s["M"],s["L"]
m,C,S=t["mean"],t["cov"],t["second"]
G=M.T@M+L.T@L
I=np.eye(64)
Cg=.8*C+.2*np.diag(np.diag(C))+.0005*I
B=W0@Cg@W0.T
sd=np.sqrt(np.diag(B))
alpha=(W0@m+b)/sd
p=ndtr(alpha)
rho=np.clip(B/sd[:,None]/sd[None,:],-.999999,.999999)
np.fill_diagonal(rho,0.)
nodes,weights=leggauss(64)
P=np.outer(p,p)
ai,aj=alpha[:,None],alpha[None,:]
for node,weight in zip(nodes,weights):
    r=rho*(node+1)/2
    den=1-r*r
    P+=(rho*weight/2)*np.exp(-(ai*ai-2*r*ai*aj+aj*aj)/(2*den))/(2*np.pi*np.sqrt(den))
np.fill_diagonal(P,p)
P=(P+P.T)/2
R=G*P+.02*np.diag(np.diag(G))
print("standardized row-location quantiles",np.quantile(alpha,[0,.1,.25,.5,.75,.9,1]))
print("orthant marginal quantiles",np.quantile(p,[0,.1,.25,.5,.75,.9,1]))
print("metric eigenvalue range",np.linalg.eigvalsh(R)[[0,-1]])
ev,Q=np.linalg.eigh(R)
Rh=(Q*np.sqrt(ev))@Q.T
Ri=(Q/np.sqrt(ev))@Q.T
def compress(name,T):
    v,Q=np.linalg.eigh(T)
    Th=(Q*np.sqrt(v))@Q.T
    Ti=(Q/np.sqrt(v))@Q.T
    A,z,B=np.linalg.svd(Rh@W0@Th,full_matrices=False)
    zz=np.sqrt(z[:24])
    U=(Ri@A[:,:24])*zz
    V=zz[:,None]*(B[:24]@Ti)
    np.savez("/work/"+name+".npz",U=U.astype("float64"),V=V.astype("float64"))
    E=U@V-W0
    print(name,"summary weight residual",np.sum((E.T@R@E)*S),
          "unweighted residual",np.linalg.norm(E))
for shrink in [.05,.2,.5]:
    T=np.outer(m,m)+(1-shrink)*C+shrink*np.diag(np.diag(C))+.0005*I
    compress(f"geometry_cov{int(shrink*100):02d}",T)
Ts=[]
for dr,dc in [(-1,0),(1,0),(0,-1),(0,1)]:
    A=np.zeros((64,64))
    for r in range(8):
        for c in range(8):
            rr,cc=r-dr,c-dc
            if 0<=rr<8 and 0<=cc<8: A[8*r+c,8*rr+cc]=1
    Ts.append(.75*I+.25*A)
T=.6*S+sum(.1*A@S@A.T for A in Ts)
T=.9*T+.1*(np.outer(m,m)+np.diag(np.diag(C)))+.0005*I
compress("geometry_spatial",T)
np.savez("/work/geometry_metric.npz",R=R,P=P)
