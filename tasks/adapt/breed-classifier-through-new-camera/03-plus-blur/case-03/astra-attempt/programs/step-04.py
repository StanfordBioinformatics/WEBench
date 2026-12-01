# WHY: Construct small operator Gram matrices from camera blur and a fixed analytic multiscale metric.
# This is least squares between convolution operators/weight tensors, not network evaluations or fitting to examples.
import numpy as np
from scipy.linalg import solve
S=np.load("/work/source_arrays.npz")
N=64
ix=np.arange(N)
blur=S["cam_blur"]
B=np.zeros((N,N))
for i in range(N):
    for off,tap in zip(range(-5,6),blur):
        j=i+off
        if j<0: j=-j
        if j>=N: j=2*N-2-j
        B[i,j]+=tap
print("blur constant-preservation error",np.max(np.abs(B.sum(axis=1)-1)))
centers=np.arange(0,N,2)
def patch_metric(M, offsets):
    inds=centers[:,None]+np.asarray(offsets)[None,:]
    valid=(inds>=0)&(inds<N)
    idx=np.clip(inds,0,N-1)
    return np.mean(M[idx[:,:,None],idx[:,None,:]]*
                   valid[:,:,None]*valid[:,None,:],axis=0)
scales=2.**np.arange(-1,7)
G=np.zeros((15,15)); H=G.copy(); J=G.copy()
blur_var=0.
for scale in scales:
    R=np.exp(-.5*((ix[:,None]-ix[None,:])/scale)**2)
    BR=B@R
    BRB=BR@B.T
    G+=np.kron(patch_metric(BRB,[-1,0,1]),patch_metric(BRB,[-2,-1,0,1,2]))/len(scales)
    H+=np.kron(patch_metric(BR,[-1,0,1]),patch_metric(BR,[-2,-1,0,1,2]))/len(scales)
    J+=np.kron(patch_metric(R,[-1,0,1]),patch_metric(R,[-2,-1,0,1,2]))/len(scales)
    blur_var+=np.mean(np.diag(BRB))**2/len(scales)
K=S["conv1_w"].reshape(32,3,15)
L=solve(G,H@K.reshape(-1,15).T,assume_a="pos").T.reshape(K.shape)
one=np.ones(15)
g1=solve(G,one,assume_a="pos")
anchor=g1/(one@g1)
L+=((K-L).sum(axis=2))[:,:,None]*anchor
colour=.85*np.ones((3,3))+.15*np.eye(3)
def energy(X,M,Y):
    return np.einsum("icp,pq,cd,idq->i",X,M,colour,Y)
es=energy(K,J,K); el=energy(L,G,L); cross=energy(L,H,K)
base=K.sum(axis=2)[:,:,None]*anchor
res=L-base
eb=energy(base,G,base); er=energy(res,G,res)
restoration=np.sqrt(np.maximum(es-eb,0)/er)
print("multiscale metric scales",scales)
print("G condition",np.linalg.cond(G),"blur variance ratio",blur_var)
print("Per filter: source metric norm, projection relative residual, correlation, DC-preserving RMS factor")
for i in range(32):
    print(i,round(float(np.sqrt(es[i])),4),
          round(float(np.sqrt(max(es[i]+el[i]-2*cross[i],0)/es[i])),4),
          round(float(cross[i]/np.sqrt(es[i]*el[i])),4),
          round(float(restoration[i]),4))
A=S["cam_gain"][0]*S["cam_mix"]
ga=S["cam_gamma"]
rads=np.sqrt(blur_var*np.diag(A@colour@A.T))
def power_mean(r,alpha):
    return ((1+r)**(alpha+1)-(1-r)**(alpha+1))/(2*r*(alpha+1))
eq=power_mean(rads,ga)
eq2=power_mean(rads,2*ga)
esq=power_mean(rads,ga+1)
a=(esq-eq)/(eq2-eq**2)
d=2*a*(1-eq)
print("gamma integration half-spans",rads)
print("inverse gamma slopes",a,"offsets in standardized u",d)
print("RGB standardized bias",np.linalg.solve(A,d))
# Camera-equation diagnostics along the neutral-colour axis, with no neural-network computation.
p=np.linspace(0,1,11)
u=.5+A.sum(axis=1)[:,None]*(p[None,:]-.5)
y=.5*(2*u)**ga[:,None]
phat=.5+np.linalg.solve(A,a[:,None]*(y-.5)+d[:,None]/4)
print("neutral-axis camera-inverse RGB errors (rows R,G,B; columns 0,.1,...,1)")
print(np.round(phat-p[None,:],4))
np.savez("/work/operator_design.npz",G=G,H=H,J=J,K=K,L=L,base=base,
         restoration=restoration,colour=colour,scales=scales,blur_var=blur_var,
         gamma_slope=a,gamma_offset=d)
