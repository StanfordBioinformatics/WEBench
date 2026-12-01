# WHY: Compare adjacent-layer Gram matrices and class-direction alignments using weights only.
import numpy as np
D=np.load('/work/head.npz'); A,b,F,fb=[D[k] for k in ['A','b','F','fb']]
C=np.asarray(W['conv6_w']).reshape(128,-1)
np.set_printoptions(precision=4,suppress=True,linewidth=180)
R=A@F
R=R-R.mean(0)
G=F.T@F
for version,C0 in [('raw',C),('rownorm',C/np.linalg.norm(C,axis=1)[:,None]),('centered',C-C.mean(0))]:
    K=C0@C0.T
    print(version,'Gram corr',np.corrcoef(G.ravel(),K.ravel())[0,1])
    U,S,V=np.linalg.svd(C0,full_matrices=False)
    for eps in [.1,.3,1.]:
        inv=(U/(S*S+eps))@U.T
        measure=np.sum((R@inv)*R,axis=1)/(np.sum(R*R,axis=1))
        print('inverse scale',eps,measure)
    measure1=np.sum((R@G)*R,axis=1)/np.sum(R*R,axis=1)
    measure2=np.sum((R@K)*R,axis=1)/np.sum(R*R,axis=1)
    print('class Rayleigh F / C',measure1/measure2)
    # Compare the head and frozen-trunk metrics after least-squares affine calibration.
    XX=np.column_stack([K.ravel(),np.eye(128).ravel()])
    coeff=np.linalg.lstsq(XX,G.ravel(),rcond=None)[0]
    residual=G-coeff[0]*K-coeff[1]*np.eye(128)
    print('affine coefficients',coeff,'class residuals',np.sum((R@residual)*R,axis=1)/np.sum(R*R,axis=1))
print('class A norm',np.linalg.norm(A,axis=1))
print('class AF norm',np.linalg.norm(R,axis=1))
print('AF squared / A squared',np.sum(R*R,axis=1)/np.sum((A-A.mean(0))**2,axis=1))
