# WHY: Measure residual class-weight structure after analytically specified nuisance projections.
import numpy as np
from scipy.linalg import orth
np.set_printoptions(precision=4,suppress=True,linewidth=190)
A=np.asarray(W["fc1_w"]); B=np.asarray(W["fc2_w"]); b=np.asarray(W["fc2_b"])
D=np.load("/work/head_geometry.npz"); G=D["G"]; C=D["C"]; q=D["q"][:128]
lost=[0,1,2,3,4,5,8,10,11];kept=[6,7,9]
mu=B.mean(0); m=A.mean(1); one=np.ones(128)
dirs=np.stack([mu,m,one,q])
print("cosines mu, A-rowmean, ones, q:\n",dirs@dirs.T/np.outer(np.linalg.norm(dirs,axis=1),np.linalg.norm(dirs,axis=1)))
P0=np.eye(12)-np.ones((12,12))/12
basis_sets={
    "none":np.zeros((128,0)),
    "mu":mu[:,None],
    "mu_and_ones":np.column_stack([mu,one]),
    "mu_and_Amean":np.column_stack([mu,m]),
    "mu_ones_Amean":np.column_stack([mu,one,m]),
    "all_group_means":(G@B).T
}
for name,Q in basis_sets.items():
    Q=orth(Q)
    R=P0@B-(P0@B@Q)@Q.T
    qres=q-(q@Q)@Q.T
    print("\n",name,"q-residual norm, sum, dot Amean",np.linalg.norm(qres),qres.sum(),qres@m)
    print("contrast norms",np.linalg.norm(C@R,axis=1))
    print("contrast dot ones",(C@R)@one)
    print("contrast dot Amean",(C@R)@m)
    print("linear composed contrast norms",np.linalg.norm(C@R@A,axis=1))
    print("group contrast norm",np.linalg.norm((G-G.mean(0))@R,axis=1))
print("fc2 class contrast, nuisance projection coefficients:")
Q=np.column_stack([mu,one,m])
print(np.linalg.lstsq(Q,(P0@B).T,rcond=None)[0].T)
