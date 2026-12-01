# WHY: Analyze incoming/outgoing weight alignment and BN-derived centering; no network is evaluated.
import numpy as np
from scipy.linalg import svd
D=np.load('/work/inspection.npz')
A,b,F=D['A'],D['b'],D['F']
n=np.linalg.norm(A,axis=1)
U=A/n[:,None]
C=U@U.T
G=F.T@F
gn=np.sqrt(np.diag(G))
R=G/np.outer(gn,gn)
mask=~np.eye(128,dtype=bool)
print("conv/F cosine correlation:",np.corrcoef(C[mask],R[mask])[0,1])
neg=C.copy();np.fill_diagonal(neg,np.inf)
print("minimum conv cosine per channel:",np.quantile(neg.min(axis=1),[0,.1,.5,.9,1]))
print("cosine FC partners positive/negative:")
for i in range(12):
    p=np.argsort(C[i])[-2]
    q=np.argmin(C[i])
    print(i,p,round(C[i,p],3),round(R[i,p],3),q,round(C[i,q],3),round(R[i,q],3))
for name,M in [('F A',F@A),('F normalized A',F@U),('fc2 F A',W['fc2_w']@F@A),
               ('F',F),('A',A)]:
    _,s,_=svd(M,full_matrices=False)
    print(name, "sv first20",np.round(s[:20],4),
          "energy6/12/24", [np.sum(s[:k]**2)/np.sum(s**2) for k in (6,12,24)])
# Theoretical Gaussian BN-channel means, used only as a weight-centering diagnostic.
from scipy.special import ndtr
gamma5=W['bn5_gamma']; beta5=W['bn5_beta']
m5=gamma5*np.exp(-.5*(beta5/gamma5)**2)/np.sqrt(2*np.pi)+beta5*ndtr(beta5/gamma5)
# Average zero-padding occupancy of each vertical kernel tap on the 8-row feature map.
occ=np.array([5,6,7,8,7,6,5])/8
center=np.einsum('ick,c,k->i',A.reshape(128,128,7),m5,occ)+b
print("theoretical centering vs bn6 beta:",np.quantile(center-W['bn6_beta'],[0,.1,.5,.9,1]))
print("bn6 gamma mean/std",np.mean(W['bn6_gamma']),np.std(W['bn6_gamma']))
print("F column norms",np.quantile(gn,[0,.1,.5,.9,1]))
print("F row sums",np.quantile(F.sum(axis=1),[0,.1,.5,.9,1]))
print("FC2 column norms",np.quantile(np.linalg.norm(W['fc2_w'],axis=0),[0,.1,.5,.9,1]))
