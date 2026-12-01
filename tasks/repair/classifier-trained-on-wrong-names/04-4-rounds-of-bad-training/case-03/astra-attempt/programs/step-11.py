# WHY: Design a conservative, trunk-anchored rank-two correction while protecting intact lost-class weight-product contrasts.
import numpy as np
from scipy.linalg import fractional_matrix_power
from scipy.optimize import least_squares
np.set_printoptions(precision=6,suppress=True,linewidth=180)
Z=np.load("/work/shared_repair.npz");A=Z["A"].copy();B=Z["B"].copy()
F=W["conv6_w"].reshape(128,-1);G=F@F.T
groups=[[0,3,6,7],[11,1,2,4],[8,5,9,10]]
lost=np.concatenate([B[g[1:]]-B[g[1:]].mean(0) for g in groups])[:,:128]
grp=np.stack([B[g].mean(0) for g in groups])[:,:128];grp-=grp.mean(0)
e=np.ones(128)/np.sqrt(128)
def basis(X,tol=1e-9):
    u,s,v=np.linalg.svd(X,full_matrices=False)
    return u[:,s>tol]
EL=basis((np.eye(128)-np.outer(e,e))@(lost@A[:,:128]).T)
protect=basis(np.column_stack([e,EL]))
E=basis((np.eye(128)-protect@protect.T)@(grp@A[:,:128]).T)
H=A[:,:128].T@A[:,:128]
kappa=np.trace(EL.T@H@EL)/np.trace(EL.T@G@EL)
Hs=E.T@H@E;Ts=kappa*(E.T@G@E)
def root(M,p):
    z,U=np.linalg.eigh((M+M.T)/2)
    return (U*np.maximum(z,1e-12)**p)@U.T
Hsroot=root(Hs,.5);Hsinv=root(Hs,-.5)
M=Hsinv@root(Hsroot@Ts@Hsroot,.5)@Hsinv
print("protected dimension",protect.shape[1],"group edit dimension",E.shape[1],"reference scale",kappa)
print("group H/G diagonal ratios",np.diag(Hs)/np.diag(E.T@G@E))
print("full correction multiplier eigenvalues",np.linalg.eigvalsh(M))
def model(Ax,alpha):
    met=np.eye(128)+alpha*(Ax@Ax.T)
    tr=np.stack([B[g[0],:128] for g in groups]);lr=np.stack([B[g[1:],:128].mean(0) for g in groups])
    er=np.concatenate([B[g[1:],:128]-B[g[1:],:128].mean(0) for g in groups])
    tr-=tr.mean(0);lr-=lr.mean(0)
    c=np.sum((er@met)*er)/6;Vl=np.sum((lr@met)*lr)/2;Vt=np.sum((tr@met)*tr)/2;C=np.sum((tr@met)*lr)/2;mg=Vl-c/12
    fit=least_squares(lambda z:[z[0]*mg-z[1]*c/4-C,z[0]**2*mg+z[1]**2*3*c/4-Vt],[1,1],bounds=([.1,.1],[3,3]))
    return fit.x
variants={}
for strength in [0,.5,1.]:
    Ms=root(M,strength)
    Ac=A.copy()
    Ac[:,:128]+=A[:,:128]@E@(Ms-np.eye(E.shape[1]))@E.T
    variants["A_"+str(strength)]=Ac
    dA=Ac-np.column_stack([W["fc1_w"],W["fc1_b"]])
    print("strength",strength,"edit norm",np.linalg.norm(dA),"rank",np.linalg.matrix_rank(dA,tol=1e-10),
          "fc1 norm",np.linalg.norm(Ac),"protected product change",np.linalg.norm(lost@(Ac-A)))
    for alpha in [.25,.5,1]:
        print("  output coupled-metric alpha",alpha,"k,r",model(Ac,alpha))
np.savez("/work/structured_repair_candidates.npz",B=B,**variants)
