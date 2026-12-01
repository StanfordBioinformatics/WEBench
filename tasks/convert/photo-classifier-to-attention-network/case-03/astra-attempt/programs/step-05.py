# WHY: Contract kernels using analytic covariance and rectifier formulas.
# All quantities come from weights and weight-derived normalization relations;
# no specific input or hidden activation is computed.
import numpy as np, sys, time
sys.path.insert(0,'/work')
from weight_math import *
w=np.load('/work/source_weights.npz')
n=np.load('/work/normalization.npz')
C=np.load('/work/input_covariance.npz')['C']
saved={}
slopes={}
for i in [1,2]:
    C=conv_cov(C,w[f'conv{i}_w'],stride=2,pad=((1,2) if i==1 else (2,1)),border=True)
    print('conv',i,'predicted scale mean',std0(C).mean())
    C=rescale_cov(C,n[f'sig{i}'])
    C,mean,slopes[i]=relu_cov(C,n[f'm{i}'])
    saved[f'C{i}']=C
    print('  rectifier slope range',np.round([slopes[i].min(),slopes[i].mean(),slopes[i].max()],3))
C=conv_cov(C,w['conv3_w'],pad=(2,2),dilation=2,border=True)
s=std0(C)
# Average within-pool pair correlation, used in a fixed moment-matched
# approximation of the maximum of four correlated Gaussian variables.
offsets=[(0,0),(0,1),(1,0),(1,1)]
rho=np.zeros(96)
for a in offsets:
    for b in offsets:
        if a!=b:
            rho+=np.array([C[j,j,(a[0]-b[0])%16,(a[1]-b[1])%16] for j in range(96)])/(12*s*s)
rho=np.clip(rho,0.,.995)
max_mean=1.029375373003964
max_var=.491715236874741
shift=np.sqrt(1-rho)*max_mean
scale=np.sqrt(rho+(1-rho)*max_var)
sig3=np.array([infer_scale(m,t,a,b) for m,t,a,b in zip(n['m3'],n['mu3'],shift,scale)])
C=rescale_cov(C,sig3)
av=np.zeros((96,96,2,2))
for j in range(96): av[j,j]=.25
C=conv_cov(C,av,stride=2,pad=(0,0))
C=rescale_cov(C,sig3*scale)
C,mean,slopes[3]=relu_cov(C,n['m3']+shift*sig3)
saved['C3']=C
print('pool correlation/scale/slope means',rho.mean(),sig3.mean(),slopes[3].mean())
a=full_conv4(w['conv4_w'])
# Border attenuation applies to the branch, not to the residual identity.
H=spectral_kernel(a,8,pad=(1,1),border=True)
H+=np.eye(96)[None,None,:,:]
S=np.fft.fft2(C).transpose(2,3,0,1)
C=np.fft.ifft2(((H@S)@H.swapaxes(-1,-2).conj()).transpose(2,3,0,1)).real
print('conv4 residual predicted scale mean',std0(C).mean())
C=rescale_cov(C,n['sig4'])
C,mean,slopes[4]=relu_cov(C,n['m4'])
saved['C4']=C
for i in [5,6]:
    C=conv_cov(C,w[f'conv{i}_w'],pad=((0,3) if i==5 else (3,0)),border=True)
    print('conv',i,'predicted scale mean/range',std0(C).mean(),std0(C).min(),std0(C).max())
    if i==5:
        C=rescale_cov(C,n['sig5'])
        m=n['m5']
    else:
        m=n['K6']@n['mu5']+w['conv6_b']
    C,mean,slopes[i]=relu_cov(C,m)
    saved[f'C{i}']=C
    saved[f'mean{i}']=mean
    print('  post mean / slope',mean.mean(),slopes[i].mean())
B=np.eye(32)
for i in range(2,7):
    A=n[f'K{i}'].copy()
    if i==4: A+=np.eye(96)
    B=(slopes[i][:,None]*A)@B
sv=np.linalg.svd(B,compute_uv=False)
print('contracted 128x32 map singular values',np.round(sv,4))
print('attention direction in early feature coordinates:',np.round(w['attn_q']@B,4))
np.savez('/work/moment_contraction.npz',B=B,**saved,
         **{f'slope{i}':v for i,v in slopes.items()},sig3=sig3,poolrho=rho)
