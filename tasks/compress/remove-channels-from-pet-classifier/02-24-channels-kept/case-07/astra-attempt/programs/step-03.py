# WHY: Construct BN-scaled weight geometries and measure polynomial weight-tensor energies.
# No images, network evaluations, or activation targets are used.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
from scipy.optimize import nnls
S=np.load("/work/source_weights.npz")
v=S["conv6_w"].astype(float)[:,:,:,0]
v*= (S["bn6_gamma"]/np.sqrt(S["bn6_var"]+1e-5))[:,None,None]
f=S["fc1_w"].astype(float)
ga=S["bn6_gamma"].astype(float)
be=S["bn6_beta"].astype(float)
g5=S["bn5_gamma"].astype(float); b5=S["bn5_beta"].astype(float)
t5=b5/g5
phi5=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
m5=g5*phi5+b5*ndtr(t5)
var5=(g5*g5+b5*b5)*ndtr(t5)+g5*b5*phi5-m5*m5
p=S["conv5_w"].astype(float).reshape(128,-1)
p/=np.linalg.norm(p,axis=1,keepdims=True)
C=p@p.T
Crect=.65*C+.35*C*C
Crect*=np.sqrt(var5[:,None]*var5[None,:])
print("BN5 scalar moment ranges", m5.min(),m5.max(),var5.min(),var5.max())
dist=np.abs(np.arange(7)[:,None]-np.arange(7)[None,:])
basis=[]
labels=[]
for name,c in [("diag",np.diag(var5)),("channel",Crect)]:
    for decay in [0,.2,.4,.6,.8,1.]:
        st=decay**dist
        basis.append(np.einsum("ick,cd,kl,jdl->ij",v,c,st,v,optimize=True))
        labels.append((name,decay))
a=np.array([np.diag(x) for x in basis]).T
co,err=nnls(a,ga**2)
M=sum(c*x for c,x in zip(co,basis))
print("nonnegative metric mix",[(lab,round(float(c),5)) for lab,c in zip(labels,co) if c>1e-5])
print("variance relative residual",err/np.linalg.norm(ga**2))
print("fitted diagonal ratios",np.quantile(np.diag(M)/ga**2,[0,.1,.5,.9,1]))
t=be/ga
phi=np.exp(-t*t/2)/np.sqrt(2*np.pi)
coeff=[ga*phi+be*ndtr(t),ga*ndtr(t)]
for n in range(2,13):
    coeff.append(ga*phi*eval_hermitenorm(n-2,-t)/np.sqrt(factorial(n)))
coeff=np.array(coeff)
np.savez("/work/geometry.npz",M=M,metric_mix=co,metric_labels=np.array(labels,dtype=str),
         coeff=coeff,mean5=m5,var5=var5,Crect=Crect)
for name,m in [("raw",v.reshape(128,-1)@v.reshape(128,-1).T),("upstream",M)]:
    r=m/np.sqrt(np.diag(m)[:,None]*np.diag(m)[None,:])
    print(name,"degree energies")
    e=[]
    for n in range(1,13):
        fn=f*coeff[n][None,:]
        energy=np.sum((fn.T@fn)*r**n)
        e.append(energy)
        print(n,float(energy))
    print("fraction first-degree",e[0]/sum(e))
    print("relative constant norm",np.linalg.norm(f@coeff[0]+S["fc1_b"]))
    np.fill_diagonal(r,-np.inf)
    print("nearest cos quantiles",np.quantile(r.max(1),[0,.1,.5,.9,1]))
