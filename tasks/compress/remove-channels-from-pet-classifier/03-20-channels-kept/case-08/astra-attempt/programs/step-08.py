# WHY: Diagnose residuals using weight-tensor contractions and classifier weight geometry only.
import sys,numpy as np
sys.path.insert(0,"/work")
from tensor_factor import TensorFactor
obj=TensorFactor()
x=np.load("/work/optimized1.npz")["x"]
z=obj.evaluate(x,details=True)
U,t,norms,X,Y,dc,da,dv,mc=obj.geometry(x)
B=z["B"]; A=obj.Ab; M=np.load("/work/objective_weights.npz")["M"]
gs=np.ones_like(obj.G); xs=np.ones_like(X); ys=np.ones_like(Y)
totals=np.zeros(3); residuals=np.zeros(3)
for n in range(obj.degree):
    gs*=obj.G; xs*=X; ys*=Y
    kt=obj.wn[n]*np.einsum("ri,qj,rqij->ij",obj.Ds[n],obj.Ds[n],gs,optimize=True)
    kx=obj.wn[n]*np.einsum("ri,qj,rqij->ij",obj.Ds[n],dc[n],xs,optimize=True)
    ky=obj.wn[n]*np.einsum("ri,qj,rqij->ij",dc[n],dc[n],ys,optimize=True)
    T=A@kt@A.T
    E=T-A@kx@B.T-B@kx.T@A.T+B@ky@B.T
    matrices=[M,np.eye(128),np.array(W["fc2_w"],float).T@np.array(W["fc2_w"],float)]
    q=np.array([np.sum(m*T) for m in matrices])
    e=np.array([np.sum(m*E) for m in matrices])
    totals+=q; residuals+=e
    print("order",n+1,"source energy",round(q[0],6),"relative residual",np.round(e/np.maximum(q,1e-12),5))
print("total relative residual weighted fc1, unweighted fc1, linear fc2",residuals/totals)
F2=np.array(W["fc2_w"],float); F2-=F2.mean(0)
norm=np.linalg.norm(F2,axis=1)
cos=F2@F2.T/norm[:,None]/norm[None,:]; np.fill_diagonal(cos,-2)
print("classifier row norm range",norm.min(),norm.max())
print("closest classifier rows",[(i,np.argsort(cos[i])[-3:][::-1].tolist()) for i in range(37)])
# A fixed graph of five closest classifier weight rows per breed.
dist=np.sum((F2[:,None,:]-F2[None,:,:])**2,axis=2)
edges=np.zeros((37,37))
for i in range(37):
    js=np.argsort(dist[i])[1:6]
    edges[i,js]=1/np.maximum(dist[i,js],1e-8)
edges=(edges+edges.T)/2
lap=np.diag(edges.sum(1))-edges
Q=F2.T@lap@F2
Q*=np.sum(F2*F2)/np.trace(Q)
MG=Q+np.diag(np.diag(Q))
print("main metric eigenvalue quantiles",np.quantile(np.linalg.eigvalsh(M),[0,.5,.9,1]))
print("neighbor metric eigenvalue quantiles",np.quantile(np.linalg.eigvalsh(MG),[0,.5,.9,1]))
np.savez("/work/neighbor_metric.npz",M=MG,edges=edges)
