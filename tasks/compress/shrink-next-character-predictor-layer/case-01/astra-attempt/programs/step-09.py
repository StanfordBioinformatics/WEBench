# WHY: Build the submission by minimizing a fixed, entirely weight-derived quadratic matrix error; no behavioral targets or network evaluations are used.
import numpy as np
from scipy.special import ndtr
w={k:np.asarray(v,dtype=np.float64) for k,v in W.items()}
geom=np.load('/work/compression_geometry.npz')
noise=np.load('/work/corrected_metric_noise.npy')
p=np.load('/work/character_prior.npy')
d=128; P=np.eye(d)-np.ones((d,d))/d
E=w['tok_emb']; mt=p@E
St=(E-mt).T@(p[:,None]*(E-mt))
L0=P@np.diag(w['l0_ln1_g'])/float(geom['rms0'])
extra=np.zeros((d,d))
for j,K in enumerate(geom['kernels']):
    F=L0@w['l0_attn_qkv_w'][:,256+32*j:288+32*j]@w['l0_attn_proj_w'][32*j:32*j+32]
    collision=np.sum(K*K,axis=1)
    inflation=np.exp(noise[j])
    adjusted=inflation*collision/(1+(inflation-1)*collision)
    extra+=(adjusted-collision).mean()*(F.T@St@F)
S=P@(geom['positional_cov']+geom['token_cov']+extra)@P
m=geom['residual_mean']@P
total=np.trace(S)+m@m
rms=np.sqrt(total/d+1e-5)
# Radial correction and a small isotropic ridge are covariance-matrix operations.
J=P-np.outer(m,m)/total
Cz=(J@S@J+np.trace(S@S)/(2*total**2)*np.outer(m,m))/rms**2
Cz=.98*Cz+.02*(np.trace(Cz)/(d-1))*P
G=np.diag(w['l0_ln2_g'])
C=G@Cz@G
mu=m@G/rms+w['l0_ln2_b']
M=w['l0_mlp_in_w']; b=w['l0_mlp_in_b']
D=w['l0_mlp_out_w']@P
# Fixed residual/direct-head/block-1-linear-path weight geometry.
H=P@(w['lnf_g'][:,None]*(w['head_w']-w['head_w'].mean(axis=1,keepdims=True)))
T1=P@(w['l1_ln2_g'][:,None]*w['l1_mlp_in_w'])@w['l1_mlp_out_w']@P
Gh=H@H.T
Gp=(T1@H)@(T1@H).T
Gout=.5*P+.25*Gh*(d-1)/np.trace(Gh)+.25*Gp*(d-1)/np.trace(Gp)
GD=D@Gout@D.T
# A PSD angular weight kernel, with salience determined by normalized affine weights.
Q=M.T@C@M
sigma=np.sqrt(np.maximum(np.diag(Q),1e-14))
corr=np.clip(Q/np.outer(sigma,sigma),-1,1)
salience=ndtr((b+mu@M)/sigma)
sd=np.sqrt(salience*(1-salience))
K=np.outer(salience,salience)+(2/np.pi)*np.arcsin(corr)*np.outer(sd,sd)
R=GD*K
R=(R+R.T)/2
ev,U=np.linalg.eigh(C)
keep=ev>ev.max()*1e-12
L=(U[:,keep]*np.sqrt(ev[keep]))@U[:,keep].T
Li=(U[:,keep]/np.sqrt(ev[keep]))@U[:,keep].T
Z=L@M
Sleft=Z@R@Z.T
vals,V=np.linalg.eigh((Sleft+Sleft.T)/2)
U20=V[:,-20:][:,::-1]
A0=Li@U20
B0=U20.T@Z
# Rebalance the factors without changing their product.
qa,ra=np.linalg.qr(A0,mode='reduced')
u,s,vt=np.linalg.svd(ra@B0,full_matrices=False)
A=(qa@u)*np.sqrt(s)
B=np.sqrt(s)[:,None]*vt
X=A@B
bnew=b+mu@(M-X)
np.savez('/work/answer.npz',A=A.astype(np.float64),B=B.astype(np.float64),b_in=bnew.astype(np.float64))
np.savez('/work/final_design_metrics.npz',C=C,mean=mu,R=R,source=M,
         eigvals=vals,output_geometry=Gout)
print('Weight-space metric retained:',vals[-20:].sum()/vals.sum())
print('Normalized preprojection energy retained:',
      1-np.trace((M-X).T@C@(M-X))/np.trace(M.T@C@M))
print('Metric covariance trace:',np.trace(C),'nominal residual RMS:',rms)
print('Normalized affine-weight quantiles:',np.quantile((b+mu@M)/sigma,[0,.1,.25,.5,.75,.9,1]))
print('Factor shapes/dtypes:',A.shape,A.dtype,B.shape,B.dtype,bnew.shape,bnew.dtype)
print('Product singular values:',s)
print('Bias range:',bnew.min(),bnew.max(),'raw relative matrix error:',np.linalg.norm(M-X)/np.linalg.norm(M))
# A raw-SVD reference is constructed independently, solely for optional diagnostics.
u0,s0,v0=np.linalg.svd(M,full_matrices=False)
np.savez('/work/raw_svd_reference.npz',A=u0[:,:20]*np.sqrt(s0[:20]),
         B=np.sqrt(s0[:20])[:,None]*v0[:20],b_in=b.copy())
