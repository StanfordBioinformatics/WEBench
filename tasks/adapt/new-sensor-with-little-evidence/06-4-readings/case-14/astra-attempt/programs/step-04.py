# WHY: Compute posterior predictive moments and the optimal affine sensor correction.
# All calculations use calibration parameters, covariance statistics, and weight matrices.
import numpy as np
s=np.load('/work/source.npz'); e=np.load('/work/evidence.npz')
p=np.load('/work/calibration_posterior.npz')['samples'].reshape(-1,24)
C=e['C']; mu=s['mu']; P=s['P']; planes=e['planes'].astype(int); i,j=planes.T
N=len(p)
sumA=np.zeros((12,12)); summ=np.zeros(12)
sumACAT=np.zeros((12,12)); summm=np.zeros((12,12))
sumD=np.zeros((12,12)); sumDb=np.zeros(12)
for q in np.array_split(p,16):
    theta=q[:,:6]; g=np.exp(q[:,6:12]); beta=q[:,12:]
    c=np.cos(theta); t=np.sin(theta)
    A=np.zeros((len(q),12,12)); D=np.zeros_like(A)
    A[:,i,i]=g*c; A[:,i,j]=-g*t; A[:,j,i]=g*t; A[:,j,j]=g*c
    D[:,i,i]=c/g; D[:,i,j]=t/g; D[:,j,i]=-t/g; D[:,j,j]=c/g
    m=np.einsum('nij,j->ni',A,mu)+beta
    sumA+=A.sum(0); summ+=m.sum(0)
    sumACAT+=(A@C@A.transpose(0,2,1)).sum(0)
    summm+=m.T@m
    sumD+=D.sum(0); sumDb+=np.einsum('nij,nj->ni',D,beta).sum(0)
EA=sumA/N; m=summ/N
noise_mean_cov=summm/N-np.outer(m,m)
Snew=sumACAT/N+noise_mean_cov
cross=C@EA.T
B=np.linalg.solve(Snew,cross.T).T
Vx=C-B@cross.T
Vz=P@Vx@P.T; Vz=(Vz+Vz.T)/2
T=s['W1']@s['W1'].T
U=s['W1']@Vz@s['W1'].T
scale1=1/np.sqrt(1+(np.pi/2)*np.diag(U))
# Gaussian/probit moment approximation for average residual first-layer covariance.
den=np.sqrt((1+(np.pi/2)*np.diag(T))[:,None]*(1+(np.pi/2)*np.diag(T))[None,:])
Htotal=(2/np.pi)*np.arcsin(np.clip((np.pi/2)*T/den,-1,1))
Hmean=(2/np.pi)*np.arcsin(np.clip((np.pi/2)*(T-U)/den,-1,1))
Hres=(Htotal-Hmean); Hres=(Hres+Hres.T)/2
v2=np.diag(s['W2']@Hres@s['W2'].T)
scale2=1/np.sqrt(1+(np.pi/2)*v2)
print('predictive mean',m)
print('predictive mean covariance eigenvalues',np.linalg.eigvalsh(noise_mean_cov))
print('whitened residual covariance eigenvalues',np.linalg.eigvalsh(Vz))
print('residual variance by whitened coordinate',np.diag(Vz))
print('first-layer scaling min/median/max',np.min(scale1),np.median(scale1),np.max(scale1))
print('second-layer scaling min/median/max',np.min(scale2),np.median(scale2),np.max(scale2))
print('approximate residual hidden covariance minimum eigenvalue',np.linalg.eigvalsh(Hres).min())
print('mean angles of EA',np.rad2deg(np.arctan2(EA[j,i],EA[i,i])))
print('mean gains of EA',np.sqrt(EA[i,i]**2+EA[j,i]**2))
np.savez('/work/correction_moments.npz',mean=m,EA=EA,Snew=Snew,B=B,Vx=Vx,Vz=Vz,
         scale1=scale1,scale2=scale2,Hres=Hres,
         inverse_mean=sumD/N,inverse_offset=sumDb/N)
