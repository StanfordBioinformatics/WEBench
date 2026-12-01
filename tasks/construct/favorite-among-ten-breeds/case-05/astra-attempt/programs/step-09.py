# WHY: Construct a fixed two-branch approximation using only source weight products and positive weight reconstruction; no networks are run.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, shutil
sys.path.insert(0,'/work')
import numpy as np
from scipy.special import ndtr
from weight_utils import *
from scipy.optimize import nnls
from scipy.linalg import solve_triangular
shutil.copy('/work/answer.npz','/work/candidate_head48.npz')
shutil.copy('/work/construction_audit.npz','/work/audit_head48.npz')
D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G=np.load('/work/weight_geometry.npz')
P=np.load('/work/construction_audit.npz')
base=dict(np.load('/work/candidate_head48.npz'))
M3=P['c3_merge']; C3=P['C3new']; mu3=P['mu3']
audit={}
# Reuse the already stated weight-only dictionary objective.
text=open('/work/build_candidate.py').read()
fun=text[text.index('def positive_dictionary'):text.index('# Subset-specific')]
exec(fun)

W4=expand_group(D['conv4_w'])
W4[np.arange(96),np.arange(96),1,1]+=1.
K6=np.eye(128)[:,:,None,None]*G['pool'][None,None,:,:]
K6=adjoint_weights(K6,D['conv6_w'])
K6*=G['gate5'][None,:,None,None]
K6=adjoint_weights(K6,D['conv5_w'])
K6*=G['gate4'][None,:,None,None]
K6=adjoint_weights(K6,W4)
K6=np.einsum('oihw,ik->okhw',K6,M3,optimize=True)
KH=np.einsum('oc,cihw->oihw',D['fc1_w']*G['gate6'][None,:],K6,optimize=True)
V=D['fc2_w'][D['subset'].astype(int)].copy()
V-=V.mean(axis=0,keepdims=True)
vb=D['fc2_b'][D['subset'].astype(int)].copy(); vb-=vb.mean()
Hcenter=G['head_center']
EH=embed_weights(KH,C3,spatial_metric(8,8,.45))
sigmaH=np.linalg.norm(EH,axis=1)
head_gate=ndtr(Hcenter/np.maximum(sigmaH,1e-8))
V6=(V*head_gate[None,:])@D['fc1_w']
importanceH=np.sum(V*V,axis=0)
importance6=np.sum(V6*V6,axis=0)
allK=np.concatenate([KH,K6],axis=0)
A=allK.transpose(0,2,3,1).reshape(-1,48)
L=psqrt(C3); Linv=psqrt(C3,inverse=True)
F=A@L
anchor=(1/np.maximum(mu3,.05))@L; anchor/=np.linalg.norm(anchor)
Fres=F-(F@anchor)[:,None]*anchor
ih=importanceH/np.mean(importanceH)
i6=importance6/np.mean(importance6)
# Equalize the two coefficient-bank energies for this fixed rank allocation.
eH=np.sum((Fres[:128*64]**2)*np.repeat(ih,64)[:,None])
e6=np.sum((Fres[128*64:]**2)*np.repeat(i6,64)[:,None])
joint_importance=np.r_[ih,i6*(eH/e6)]
_,s,Vt=np.linalg.svd(Fres*np.repeat(np.sqrt(joint_importance),64)[:,None],full_matrices=False)
basis=np.vstack([anchor,Vt[:15]])
B=basis@Linv
Q=F@basis.T
shift=np.maximum(0,np.max(-B[1:]/B[0],axis=1))+1e-8
B[1:]+=shift[:,None]*B[0]
Q[:,0]-=Q[:,1:]@shift
norm=B@mu3; B/=norm[:,None]; Q*=norm[None,:]
Kapprox=(Q@B).reshape(256,8,8,48).transpose(0,3,1,2)
full_f=Q.reshape(256,8,8,16).transpose(0,3,1,2)
EH=embed_weights(Kapprox[:128],C3,spatial_metric(8,8,.45))
E6=embed_weights(Kapprox[128:],C3,spatial_metric(8,8,.45))
sigmaH=np.linalg.norm(EH,axis=1)
sigma6pool=np.linalg.norm(E6,axis=1)
beta6pool=mean_parameter(G['mg'],sigma6pool)
head_mu=relu_gaussian_mean(Hcenter,sigmaH)
head_gate=ndtr(Hcenter/np.maximum(sigmaH,1e-8))
V6=(V*head_gate[None,:])@D['fc1_w']
importance6=np.sum(V6*V6,axis=0)
jH,MH=positive_dictionary(np.c_[EH,Hcenter],np.c_[EH,Hcenter],24,importanceH,'branch_head')
j6,M6=positive_dictionary(np.c_[E6,beta6pool],np.c_[E6,beta6pool],24,importance6,'branch_conv6')
centers=np.r_[Hcenter,beta6pool]
full_b=centers-full_f.sum((1,2,3))
chosen=np.r_[jH,128+j6]
alpha=.5
f2w=np.c_[alpha*(V@MH),(1-alpha)*(V6@M6)]
f2b=vb+V@head_mu-alpha*(V@MH)@head_mu[jH]-(1-alpha)*(V6@M6)@G['mg'][j6]
base.update(c4_w=B[:,:,None,None],c4_b=np.zeros(16),
            f1_w=full_f[chosen].reshape(48,1024),f1_b=full_b[chosen],
            f2_w=f2w,f2_b=f2b)
base={k:np.asarray(v,dtype=np.float64) for k,v in base.items()}
np.savez('/work/candidate_two_branch.npz',**base)
audit.update(K6=K6,KH=KH,Kapprox=Kapprox,head_mu=head_mu,head_gate=head_gate,
             sigma6pool=sigma6pool,beta6pool=beta6pool,V6=V6)
np.savez('/work/audit_two_branch.npz',**audit)
for start,label in [(0,'head'),(128,'conv6')]:
    old=allK[start:start+128].transpose(0,2,3,1).reshape(-1,48)@L
    new=Kapprox[start:start+128].transpose(0,2,3,1).reshape(-1,48)@L
    print(label,"rank factor squared error",round(float(np.linalg.norm(old-new)**2/np.linalg.norm(old)**2),5))
print("pooled-conv6 coefficient scales",np.round(np.quantile(sigma6pool,[0,.25,.5,.75,1]),3))
print("pooled-conv6 center coefficients",np.round(np.quantile(beta6pool,[0,.25,.5,.75,1]),3))
print("head gates",np.round(np.quantile(head_gate,[0,.25,.5,.75,1]),3))
print("two-branch final bias",np.round(f2b,3))
print("Saved /work/candidate_two_branch.npz; answer.npz has not been changed.")
