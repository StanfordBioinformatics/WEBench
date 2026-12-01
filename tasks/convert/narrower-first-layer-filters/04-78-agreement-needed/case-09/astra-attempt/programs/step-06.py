# WHY: Construct and compare analytic kernel-space transformations.
# All metrics below are products of weights with the inferred spectral metric.
import numpy as np
from scipy.linalg import null_space
z=np.load("/work/source_weights.npz")
pr=np.load("/work/refined_prior.npz")
R=pr["R"]*pr["pathpad"]; Cc=pr["Cc"]; Q=pr["Q"]; coords=pr["coords"]
I=np.flatnonzero(abs(coords[:,1])<=1)
ce,cv=np.linalg.eigh(Cc)
# Independent, unit-metric colour components. Retain invertibility.
T=np.diag(np.sqrt(ce))@cv.T@Q
V=np.einsum("ac,ocij->oaij",T,z["conv1_w"]).reshape(32,3,15)
C=np.kron(np.eye(3),R)
J=np.concatenate([I+15*c for c in range(3)])
Ct=C[np.ix_(J,J)]; L=np.linalg.cholesky(Ct)
F=V.reshape(32,45); A=F@C@F.T
B=np.linalg.solve(L,(F@C[:,J]).T).T
ds=np.zeros((27,3))
for c in range(3): ds[9*c:9*c+9,c]=1
N=np.linalg.solve(L,ds); H=null_space(N.T)
S=V.sum(2)
D=S@np.linalg.solve(N.T@N,N.T)
Y0=D+B@H@H.T
sensitivity=np.sqrt(np.sum(z["conv2_w"]**2,axis=(0,2,3)))
sensitivity/=np.sqrt(np.mean(sensitivity**2))
def restore_energy(Y):
    free=Y-D
    desired=np.diag(A)-np.sum(D*D,axis=1)
    actual=np.sum(free*free,axis=1)
    scale=np.sqrt(np.maximum(desired,0)/np.maximum(actual,1e-30))
    return D+free*scale[:,None],scale
def gram_match(Bfree,G,rank,importance):
    Gs=G*importance[:,None]*importance[None,:]
    ev,U=np.linalg.eigh((Gs+Gs.T)/2)
    inds=np.argsort(ev)[::-1][:rank]
    M=U[:,inds]*np.sqrt(np.maximum(ev[inds],0))[None,:]
    P,_,Qt=np.linalg.svd(M.T@(importance[:,None]*Bfree),full_matrices=False)
    X=(M@(P@Qt))/importance[:,None]
    return X,ev
X,ev=gram_match(B@H,A-D@D.T,H.shape[1],sensitivity)
Yjoint=D+X@H.T
Yper=np.zeros_like(Y0)
for c in range(3):
    Rc=R[np.ix_(I,I)]; Lc=np.linalg.cholesky(Rc)
    Bc=np.linalg.solve(Lc,(V[:,c]@R[:,I]).T).T
    dc=np.linalg.solve(Lc,np.ones(9))
    Hc=null_space(dc[None,:])
    Dc=V[:,c].sum(1)[:,None]*dc[None,:]/(dc@dc)
    Gc=V[:,c]@R@V[:,c].T
    Xc,_=gram_match(Bc@Hc,Gc-Dc@Dc.T,8,sensitivity)
    Yper[:,9*c:9*c+9]=Dc+Xc@Hc.T
def unwhiten(Y):
    U=np.linalg.solve(L.T,Y.T).T.reshape(32,3,3,3)
    return np.einsum("ca,oaij->ocij",np.linalg.inv(T),U)
methods={"projection":Y0,"individual_energy":restore_energy(Y0)[0],
         "joint_gram":Yjoint,"per_colour_gram":Yper,
         "half_joint_energy":restore_energy((Yjoint+Y0)/2)[0],
         "half_colour_energy":restore_energy((Yper+Y0)/2)[0]}
report={}
for name,Y in methods.items():
    At=Y@Y.T; cross=Y@B.T
    cor=np.diag(cross)/np.sqrt(np.diag(A)*np.diag(At))
    err=np.diag(A)+np.diag(At)-2*np.diag(cross)
    print("\n",name)
    print("relative kernel error:",np.sqrt(np.sum(sensitivity**2*err)/
                                          np.sum(sensitivity**2*np.diag(A))))
    print("relative Gram error:",np.linalg.norm(At-A)/np.linalg.norm(A))
    print("norm ratios:",np.round(np.sqrt(np.diag(At)/np.diag(A)),3))
    print("aligned spectral correlations:",np.round(cor,3))
    Uw=unwhiten(Y)
    print("max weight:",abs(Uw).max(),"DC error:",abs(Uw.sum((2,3))-z["conv1_w"].sum((2,3))).max())
    print("filter 30 colour-summed weights:\n",np.round(Uw[30].sum(0),3))
    report[name]=Uw
np.savez("/work/kernel_designs.npz",**report)
np.savez("/work/design_geometry.npz",A=A,B=B,D=D,H=H,L=L,T=T,
         sensitivity=sensitivity,R=R,I=I,V=V)
print("\nConv2 spatial DC-energy fractions for selected channels:")
for ch in (0,8,10,14,18,22,30):
    kk=z["conv2_w"][:,ch]
    print(ch, np.sum(kk.sum((1,2))**2)/(15*np.sum(kk*kk)))
