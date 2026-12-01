# WHY: Estimate label-merge transport from weight covariances, accounting for random-initialization covariance.
import numpy as np
from scipy.linalg import helmert
z=np.load('/work/source_weights.npz'); p=np.load('/work/provisional_design.npz')
A=z['fc1_w']; B=p['B']
groups=[[1,2,11,5],[0,3,8,7],[4,6,9,10]]
T=[];D=[];G=[]
for gr in groups:
    t=np.zeros(12);t[gr[-1]]=1;t[gr[:-1]]=-1/3;t/=np.linalg.norm(t);T.append(t)
    g=np.zeros(12);g[gr]=.5;G.append(g)
    for v in [[1,-1,0],[1,1,-2]]:
        q=np.zeros(12);q[gr[:-1]]=v;q/=np.linalg.norm(q);D.append(q)
T=np.array(T);D=np.array(D);G=np.array(G)
H=helmert(3); Q=np.vstack([T,D,H@G])
X=Q@B; X-=X.mean(1,keepdims=True)
coef=np.linalg.lstsq(X.T,A,rcond=None)[0]
C=coef-coef.mean(1,keepdims=True)
gram=X@X.T; ig=np.linalg.inv(gram)
cov=C@C.T
L=np.sqrt(3)*H.T@C[9:]
num=np.sum(C[:3]*L);den=np.sum(L*L)
noise_coef=127/384
noise=cov*0+noise_coef*ig
noise_cross=np.sqrt(3)*np.sum(noise[:3,9:]*H.T)
np.set_printoptions(precision=6,linewidth=180,suppress=True)
print("group leakage numerator/denominator:",num,den)
print("uncorrected transport coefficient:",num/den)
print("expected initialization cross term:",noise_cross)
print("noise-adjusted transport coefficient:",(num-noise_cross)/den)
print("observed target-group cross covariance:\n",cov[:3,9:])
print("initialization-predicted target-group covariance:\n",noise[:3,9:])
print("class coefficient covariance diagonals:",np.diag(cov))
print("initialization covariance diagonals:",np.diag(noise))
print("noise-adjusted covariance diagonals:",np.diag(cov-noise))
print("group covariance:\n",cov[9:,9:])
print("group output-weight covariance:\n",gram[9:,9:])
for eta in [0,(num-noise_cross)/den,num/den]:
    Cfix=C.copy()
    Cfix[:3]-=eta*L
    Cfix[:9]/=(1-eta)
    print("transport",eta)
    print("target/sibling/group mean squared coefficient norms:",
          np.mean(np.sum(Cfix[:3]**2,axis=1)),
          np.mean(np.sum(Cfix[3:9]**2,axis=1)),
          np.mean(np.sum(Cfix[9:]**2,axis=1)))
    print("structured A change norm:",np.linalg.norm(X.T@(Cfix-C)))
np.savez('/work/transport_geometry.npz',Q=Q,X=X,C=coef,H=H,
         eta_raw=num/den,eta_noise=(num-noise_cross)/den,
         init_cov=noise, cov=cov)
