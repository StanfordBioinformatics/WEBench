# WHY: Construct the camera's affine map in standardised coordinates and derive
# a covariance-based linear inverse using only camera and supplied network weights.
import numpy as np
Z=np.load('/work/source_weights.npz')
M=np.load('/work/moment_analysis.npz')
A=Z['conv1_w'].reshape(96,12)
C=M['cov_full']
mu=np.linalg.lstsq(A,Z['bn1_mean'],rcond=None)[0]
H=np.zeros((12,12))
for a in range(2):
    for b in range(2):
        s=2*a+b
        for k in range(3):
            for c in range(3):
                H[4*k+s,4*c+s]=Z['cam_resp'][a,b,k,c]
d=2*(H@np.ones(12)-np.ones(12))
active=np.flatnonzero(np.any(H!=0,axis=1))
J=H[active]
T=np.zeros((12,12))
T[:,active]=np.linalg.solve(J@C@J.T,J@C).T
e=mu-T@(H@mu+d)
E=C-T@H@C
E=(E+E.T)/2
loss=np.einsum('oi,ij,oj->o',A,E,A)
var=np.einsum('oi,ij,oj->o',A,C,A)
rat=loss/var
np.set_printoptions(precision=7,suppress=True,linewidth=150)
print("mean residual max",np.max(np.abs(A@mu-Z['bn1_mean'])))
print("mean RGB by channel/site\n",((mu+2)/4).reshape(3,2,2))
print("covariance BN residual max",np.max(np.abs(var-Z['bn1_var'])))
print("input variance",np.trace(C),"irrecoverable variance",np.trace(E))
print("conditional error eigenvalues",np.linalg.eigvalsh(E))
print("fraction conv1 variance lost: min, 10%, 25%, median, 75%, 90%, max")
print(np.quantile(rat,[0,.1,.25,.5,.75,.9,1]))
print("largest losses by conv1 channel",sorted(enumerate(rat),key=lambda z:-z[1])[:16])
print("mean normalised loss",np.mean(rat))
print("camera consistency error",np.max(np.abs(J@T[:,active]-np.eye(len(active)))))
print("effective conv1 min/max",np.min(A@T),np.max(A@T))
print("mean affine shift range",np.min(A@e),np.max(A@e))
print("covariance block diagonals")
for s in range(4):
    idx=np.arange(3)*4+s
    print(s,C[np.ix_(idx,idx)])
np.savez('/work/reconstruction.npz',C=C,mu=mu,H=H,d=d,T=T,e=e,error_cov=E,loss=loss,var=var)
