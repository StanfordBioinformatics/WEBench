# WHY: Compute weight-only affine anchors and downstream quadratic forms for a bias-aware factorization.
import numpy as np
w=np.load('/work/source_weights.npz')
geo=np.load('/work/prior_geometry.npz')
d=128; P=np.eye(d)-np.ones((d,d))/d
C0=geo['C0']; C1=geo['C1']
mu0=P@(geo['muE']+geo['muF'])
r0=np.sqrt((np.trace(C0)+mu0@mu0)/d)
a1=(mu0/r0)*w['l0_ln1_g']+w['l0_ln1_b']
Q,K,V=np.split(w['l0_attn_qkv_w'],3,axis=1)
O=w['l0_attn_proj_w']
m=P@(mu0+(a1@V+w['l0_attn_qkv_b'][256:])@O+w['l0_attn_proj_b'])
Cs=[]
for j in range(4):
    sl=slice(j*32,(j+1)*32)
    print('head',j,'self-contraction',np.trace(Q[:,sl].T@C1@K[:,sl])/np.sqrt(32))
    M=V[:,sl]@O[sl,:]
    Cs.append(M.T@C1@M)
Craw=P@(C0+.25*sum(Cs))@P
r=np.sqrt((np.trace(Craw)+m@m)/d)
mu=m/r
C=Craw/(r*r)
print('affine anchor norms',np.linalg.norm(mu0),np.linalg.norm(m),np.linalg.norm(mu))
print('rms scales',r0,r,'normalized covariance trace',np.trace(C))
g=w['l0_ln2_g']; beta=w['l0_ln2_b']
h_anchor=mu*g+beta
c=h_anchor@w['l0_mlp_in_w']+w['l0_mlp_in_b']
print('effective bias percentiles',np.percentile(c,[0,10,25,50,75,90,100]))
H=w['head_w']-w['head_w'].mean(axis=1,keepdims=True)
F=P@(w['lnf_g'][:,None]*H)
Ghead=F@F.T
Ghead*=128/np.trace(Ghead)
M1=P@(w['l1_ln2_g'][:,None]*w['l1_mlp_in_w'])@w['l1_mlp_out_w']
print('block1 linear product spectrum',np.linalg.svd(M1,compute_uv=False)[:15])
print('block1 linear product symmetric trace',np.trace(M1))
print('head-gram eig',np.linalg.eigvalsh(Ghead)[-15:][::-1])
np.savez('/work/design_geometry.npz',C=C,Craw=Craw,mu=mu,h_anchor=h_anchor,
         r=r,Ghead=Ghead,M1=M1)
