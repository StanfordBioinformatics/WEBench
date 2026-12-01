# WHY: Compare Gram matrices formed solely from weights and analytic weight kernels.
import numpy as np
from scipy.spatial.distance import cdist
w=np.load("/work/source_weights.npz")
A,a,B,C,c,D,b=w["W1"],w["b1"],w["W2"],w["W3"],w["b3"],w["W4"],w["b2"]
keep=np.setdiff1d(np.arange(16),w["lost_units"].astype(int))
active=keep[np.linalg.norm(B[keep],axis=1)>1]
ii=np.triu_indices(len(active),1)
hr,st=A[:,:48],A[:,48:]; t=np.linspace(-1,1,48)
X=np.column_stack([a,hr.mean(1),st.mean(1),hr.std(1),st.std(1),hr@t/48,st@t/48])
X=(X-X.mean(0))/X.std(0)
K=np.exp(-.3*cdist(X,X,"sqeuclidean")/7)
ev,U=np.linalg.eigh(K)
H=(U*(ev/(ev+1)))@U.T
def gramcorr(P,Q):
 return np.corrcoef(P[np.ix_(active,active)][ii],Q[np.ix_(active,active)][ii])[0,1]
def anglekernel(F):
 G=F@F.T
 norm=np.sqrt(np.maximum(np.diag(G),1e-30))
 cs=np.clip(G/(norm[:,None]*norm[None,:]),-1,1)
 return (norm[:,None]*norm[None,:])*(np.sqrt(1-cs*cs)+(np.pi-np.arccos(cs))*cs)/(2*np.pi)
first={
 "raw":np.eye(320),
 "smooth":H@H,
 "W1Gram":A@A.T,
 "W1+b1Gram":A@A.T+np.outer(a,a),
 "angularfull":anglekernel(np.column_stack([A,a])),
 "angular_summary":anglekernel(np.column_stack([hr.mean(1)*48,st.mean(1)*48,a])),
}
last={
 "raw":C.T@C,
 "W4weighted":C.T@np.diag(np.sum(D*D,axis=0))@C,
 "W4product":C.T@D.T@D@C,
 "positive":np.maximum(C,0).T@np.maximum(C,0),
 "negative":np.minimum(C,0).T@np.minimum(C,0),
 "bias":np.outer(C.T@c,C.T@c),
}
print("Rows: first-layer metric; columns:",list(last))
for name,T in first.items():
 GB=B@T@B.T
 print(name,np.round([gramcorr(GB,GL) for GL in last.values()],3))
 print("  effective rank",round(np.trace(GB[np.ix_(active,active)])**2/np.sum(GB[np.ix_(active,active)]**2),2))
print("bias predictors")
for label,v in [("Ctb3",C.T@c),("Cmean",C.mean(0)),("Cpossum",np.maximum(C,0).sum(0)),("Cnorm2",np.sum(C*C,0))]:
 print(label,"corr",np.corrcoef(v[active],b[active])[0,1],"values",np.round(v,3))
print("known b2",np.round(b,3))
np.savez("/work/weight_geometry.npz",X=X,K=K,H=H,**{"first_"+k:v for k,v in first.items()},**{"last_"+k:v for k,v in last.items()})
