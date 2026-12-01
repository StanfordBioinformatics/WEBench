# WHY: Construct weight-only channel geometries and lifted path-tensor norms for an algebraic compression.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load('/work/folded.npz')
A,b,F=D['A'],D['b'],D['F']
def coeff(t,N=12):
    t=np.asarray(t)
    p=np.exp(-t*t/2)/np.sqrt(2*np.pi)
    c=[p+t*ndtr(t), ndtr(t)]
    c += [((-1.)**(n-2))*eval_hermitenorm(n-2,t)*p/np.sqrt(factorial(n)) for n in range(2,N+1)]
    return np.array(c)
# A positive-semidefinite metric from layer-5 incoming filter geometry.
A5=W['conv5_w'].astype(float).reshape(128,-1)
g5=np.abs(W['bn5_gamma'].astype(float))
t5=W['bn5_beta'].astype(float)/g5
U5=A5/np.linalg.norm(A5,axis=1,keepdims=True)
R5=np.clip(U5@U5.T,-1,1)
c5=coeff(t5,24)*g5[None,:]
C5=sum(np.outer(c5[n],c5[n])*R5**n for n in range(1,25))
m5=c5[0]
v5=(g5*g5+W['bn5_beta']**2)*ndtr(t5)+g5*W['bn5_beta']*np.exp(-t5*t5/2)/np.sqrt(2*np.pi)-m5*m5
C5 += np.diag(np.maximum(v5-np.diag(C5),0))
sig6=np.abs(W['bn6_gamma'].astype(float))*np.sqrt(W['bn6_var']/(W['bn6_var']+1e-5))
beta6=W['bn6_beta'].astype(float)
t6=beta6/sig6
c6=coeff(t6,12)
G=F*sig6[None,:]
print('source threshold range',np.percentile(t6,[0,25,50,75,100]))
print('C5 eigenvalues',np.round(np.linalg.eigvalsh(C5)[-20:][::-1],4))
A3=A.reshape(128,128,7)
metrics={}
for name,rho,channel in [('raw',0,np.eye(128)),('upstream',0,C5),
                         ('upstream_smooth',.5,C5)]:
    spatial=rho**np.abs(np.arange(7)[:,None]-np.arange(7)[None,:]) if rho else np.eye(7)
    K=np.einsum('ict,cd,ts,jds->ij',A3,channel,spatial,A3,optimize=True)
    ns=np.sqrt(np.diag(K))
    R=K/np.outer(ns,ns)
    R=(R+R.T)/2
    ev,E=np.linalg.eigh(R)
    order=np.argsort(ev)[::-1]
    ev,E=ev[order],E[:,order]
    U=E*np.sqrt(np.maximum(ev,1e-12))[None,:]
    energies=[]
    for n in range(1,13):
        Gn=G*c6[n][None,:]
        energies.append(float(np.sum((Gn.T@Gn)*(R**n))))
    print(name,'Gram eigenvalues',np.round(ev[:25],3))
    print(name,'lifted tensor squared norms (degrees 1..12)',np.round(energies,4))
    print(name,'variance ratio against BN6',np.percentile(ns/sig6,[0,25,50,75,100]))
    metrics['U_'+name]=U
    metrics['R_'+name]=R
np.savez('/work/tensor_geometry.npz',**metrics,G=G,c6=c6,sig6=sig6,beta6=beta6,t6=t6,C5=C5)
