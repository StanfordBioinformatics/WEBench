# WHY: Save a valid candidate and inspect covariance-related weight contractions using only BN arrays and convolution weights.
import numpy as np, math
from scipy.special import ndtr, eval_hermitenorm
from scipy.optimize import nnls
A=np.load('/work/source_weights.npz'); Z=np.load('/work/tensor_setup.npz')
Q=np.load('/work/factor_clusters.npz'); U=Q['U']; D=Q['D']
t=Z['t']; m=np.exp(-t*t/2)/np.sqrt(2*np.pi)+t*ndtr(t)
ans=dict(conv6_w=(U@Z['T']).reshape(28,128,7,1),conv6_b=U@Z['tb']+float(Z['t0']),
         fc1_w=D,fc1_b=A['fc1_b']+Z['B']@m-D.sum(1)*float(Z['m0']))
np.savez('/work/answer.npz',**{k:v.astype(np.float64) for k,v in ans.items()})
np.savez('/work/candidate_isotropic.npz',**ans)
# Form covariance templates algebraically from layer-5 parameter directions.
W5=A['conv5_w'].reshape(128,-1)
N5=W5/np.linalg.norm(W5,axis=1,keepdims=True)
G5=N5@N5.T
g5=A['bn5_gamma']; t5=A['bn5_beta']/g5
phi5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
m5=g5*(phi5+t5*ndtr(t5))
v5=g5*g5*((1+t5*t5)*ndtr(t5)+t5*phi5)-m5*m5
C5=np.zeros((128,128))
for p in range(1,13):
    c=g5*(ndtr(t5) if p==1 else phi5*eval_hermitenorm(p-2,-t5)/np.sqrt(float(math.factorial(p))))
    C5+=c[:,None]*c[None,:]*G5**p
C5+=np.diag(np.maximum(0,v5-np.diag(C5)))
off=np.arange(-3,4)
mask=((np.arange(8)[:,None]+off[None,:]>=0)&(np.arange(8)[:,None]+off[None,:]<8)).astype(float)
P=mask.T@mask/8
pm=mask.mean(0)
Qpad=P-np.outer(pm,pm)
F=np.load('/work/geometry.npz')['F'].reshape(128,128,7)
def gram(C,R):
    return np.einsum('ick,cd,kl,jdl->ij',F,C,R,F,optimize=True)
padding=gram(np.outer(m5,m5),Qpad)
target=A['bn6_gamma']**2
templates=[]; names=[]
for cn,C in [('diag',np.diag(v5)),('conv5',C5)]:
    for rho in [0.,.3,.6,.9,1.]:
        templates.append(gram(C,P*rho**np.abs(off[:,None]-off[None,:])))
        names.append(cn+'_'+str(rho))
X=np.stack([np.diag(T) for T in templates],axis=1)
print('BN5 analytical scalar mean/variance ranges',np.quantile(m5,[0,.5,1]),np.quantile(v5,[0,.5,1]))
print('source BN6 target variance range',np.quantile(target,[0,.5,1]))
for name,xx in zip(names,X.T):
    scale=np.dot(xx,target-np.diag(padding))/np.dot(xx,xx)
    err=np.linalg.norm(scale*xx+np.diag(padding)-target)/np.linalg.norm(target)
    print(name,'scale',scale,'BN variance equation residual',err)
coeff,res=nnls(X,target-np.diag(padding))
print('nonnegative template coefficients',[(n,float(c)) for n,c in zip(names,coeff) if c>1e-8])
print('combined BN variance equation residual',res/np.linalg.norm(target))
K=sum(c*T for c,T in zip(coeff,templates))+padding
corr=K/np.sqrt(np.diag(K)[:,None]*np.diag(K)[None,:])
base=np.load('/work/geometry.npz')['N']; base=base@base.T
print('metric correlation with isotropic',np.corrcoef(corr[np.triu_indices(128,1)],base[np.triu_indices(128,1)])[0,1])
print('metric eigenspectrum first 20',np.linalg.eigvalsh(corr)[::-1][:20])
np.savez('/work/metric_templates.npz',corr=corr,K=K,C5=C5,v5=v5,m5=m5,padding=padding,
         coefficients=coeff,variance_residual=res/np.linalg.norm(target))
