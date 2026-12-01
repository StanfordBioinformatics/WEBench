# WHY: Construct exact spatially pooled first- and second-order convolution weight tensors.
import numpy as np, time
from scipy.special import ndtr,eval_hermitenorm,factorial
S=np.load('/work/source_arrays.npz')
M=np.load('/work/tensor_metric.npz')
rho=float(M['rho'])
Q=S['conv6_w'].astype(float).reshape(128,128,7)/np.sqrt(S['bn6_var'].astype(float)[:,None,None]+1e-5)
Q/=M['proxy_sd'][:,None,None]
V5=S['conv5_w'].astype(float).reshape(128,96,7)
g5=S['bn5_gamma'].astype(float)
t5=S['bn5_beta'].astype(float)/g5
off=np.arange(7)-3
def gram5(dx):
    R=rho**np.abs(off[:,None]-off[None,:]-dx)
    return np.einsum('ich,ht,jct->ij',V5,R,V5,optimize=True)
sd5=np.sqrt(np.diag(gram5(0)))
co=[]
phi=np.exp(-t5*t5/2)/np.sqrt(2*np.pi)
for n in range(1,13):
    co.append(g5*(ndtr(t5) if n==1 else phi*eval_hermitenorm(n-2,-t5)/np.sqrt(factorial(n))))
mix=[]
for n in range(1,13):
    R=np.zeros((8,8,7,7))
    for p in range(8):
        for q in range(8):
            vp=((p+off)>=0)&((p+off)<8)
            vq=((q+off)>=0)&((q+off)<8)
            R[p,q]=rho**(n*np.abs(p+off[:,None]-q-off[None,:]))*vp[:,None]*vq[None,:]
    mix.append(R.reshape(64,49))
blocks=[]; weights=[]
start=time.time()
for dx in range(8):
    C5x=gram5(dx)/sd5[:,None]/sd5[None,:]
    Cp=np.zeros((64,128*128))
    for n in range(1,13):
        Mc=co[n-1][:,None]*co[n-1][None,:]*C5x**n
        taps=np.einsum('ich,cd,jdt->htij',Q,Mc,Q,optimize=True)
        Cp+=mix[n-1]@taps.reshape(49,-1)
    Cp=Cp.reshape(64,128,128)
    w=(8-dx)/(64*64)
    blocks.extend(Cp)
    weights.extend([w]*64)
    if dx:
        blocks.extend(Cp.transpose(0,2,1))
        weights.extend([w]*64)
blocks=np.asarray(blocks)
weights=np.asarray(weights)
samepoint=blocks[:64].reshape(8,8,128,128)[np.arange(8),np.arange(8)].mean(axis=0)
L=np.einsum('r,rij->ij',weights,blocks)
K2=np.einsum('r,rij->ij',weights,blocks**2)
print('construction seconds',time.time()-start,'blocks',blocks.shape)
print('same-point metric reconstruction error',np.max(np.abs(samepoint-M['C'])))
print('first-order relative change from scalar approximation',np.linalg.norm(L/.42086575719354347-M['C'])/np.linalg.norm(M['C']))
lam2=float(np.load('/work/order_weights.npy')[1])
print('second-order relative change from scalar approximation',np.linalg.norm(K2/(.42086575719354347*lam2)-M['C']**2)/np.linalg.norm(M['C']**2))
print('pooled first-order diagonal quantiles',np.quantile(np.diag(L),[0,.1,.5,.9,1]))
print('pooled second-order diagonal quantiles',np.quantile(np.diag(K2),[0,.1,.5,.9,1]))
# A symmetric positive map transports the same-point metric to its BN-calibrated counterpart.
C0=M['C']; C1=np.load('/work/calibrated_metric.npz')['C']
e,u=np.linalg.eigh(C0)
half=(u*np.sqrt(e))@u.T
invhalf=(u/np.sqrt(e))@u.T
e2,u2=np.linalg.eigh(half@C1@half)
T=invhalf@(u2*np.sqrt(e2))@u2.T@invhalf
print('covariance transport error',np.max(np.abs(T@C0@T-C1)))
np.save('/work/spatial_blocks.npy',blocks)
np.savez('/work/spatial_tensors.npz',weights=weights,L=L,K2=K2,transport=T)
