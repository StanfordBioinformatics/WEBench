
import sys, numpy as np
sys.path.insert(0,'/work')
from weight_utils import *
from scipy.optimize import nnls
from scipy.linalg import solve_triangular

D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G=np.load('/work/weight_geometry.npz')
audit={}

def positive_dictionary(source,bases,k,importance,label):
    # All rows here are weight embeddings, not example activations.
    original_source=source.copy()
    original_bases=bases.copy()
    source_norm=np.linalg.norm(source,axis=1)
    base_norm=np.linalg.norm(bases,axis=1)
    source=np.c_[source,1.5*source_norm]
    bases=np.c_[bases,1.5*base_norm]
    gram=bases@bases.T
    cross=source@bases.T
    source_energy=np.sum(source*source,axis=1)
    importance=np.asarray(importance)/np.mean(importance)
    chosen=[]
    coef=np.zeros((len(source),0))
    for step in range(k):
        residual=cross.copy()
        if chosen:
            residual-=coef@gram[chosen]
        gain=np.sum(importance[:,None]*np.maximum(residual,0)**2,axis=0)/np.maximum(np.diag(gram),1e-12)
        gain[chosen]=-1
        chosen.append(int(np.argmax(gain)))
        small=gram[np.ix_(chosen,chosen)]
        ridge=1e-8*np.mean(np.diag(small))
        chol=np.linalg.cholesky(small+ridge*np.eye(len(chosen)))
        rhs=solve_triangular(chol,cross[:,chosen].T,lower=True)
        coef=np.array([nnls(chol.T,rhs[:,i],maxiter=20*len(chosen))[0] for i in range(len(source))])
    selected=np.asarray(chosen)
    error=source-coef@bases[selected]
    rel=np.sum(importance[:,None]*error**2)/np.sum(importance[:,None]*source**2)
    print(label,"selected",selected.tolist())
    print(label,"relative squared weight error",round(float(rel),5),
          "nonzeros/row",round(float(np.mean(np.sum(coef>1e-5,axis=1))),2),
          "row sum quantiles",np.round(np.quantile(coef.sum(1),[0,.25,.5,.75,1]),3))
    raw_error=original_source-coef@original_bases[selected]
    raw_relative=np.sum(importance[:,None]*raw_error**2)/np.sum(importance[:,None]*original_source**2)
    budget=(coef@base_norm[selected])/np.maximum(source_norm,1e-12)
    print(label,"unlifted error",round(float(raw_relative),5),
          "positive norm budget",np.round(np.quantile(budget,[0,.25,.5,.75,1]),3))
    audit[label+'_raw_weight_error']=np.array(raw_relative)
    audit[label+'_norm_budget']=budget
    audit[label+'_index']=selected
    audit[label+'_merge']=coef
    audit[label+'_weight_error']=np.array(rel)
    return selected,coef

# Subset-specific, weight-path importance.
vhead=G['importance_head']
v3=np.einsum('oihw,o->i',G['K']**2,vhead)
v3/=v3.mean()
v3=.75*v3+.25*G['importance_3']
v2=np.sum(D['conv3_w']**2,axis=(2,3)).T@v3
v2/=v2.mean()
v1=np.sum(D['conv2_w']**2,axis=(2,3)).T@v2
v1/=v1.mean()

# First convolution: moment-preserving 5 -> 3 spatial compression.
w1all=project_kernel(D['conv1_w'],[-1,0,1],[-2,-1,0,1,2],rho=.85,moment=1.)
e1src=embed_weights(D['conv1_w'],G['C0'],spatial_metric(3,5,.85))
e1new=embed_weights(w1all,G['C0'],spatial_metric(3,3,.85))
a1=np.linalg.norm(e1src,axis=1)/np.maximum(np.linalg.norm(e1new,axis=1),1e-10)
a1=np.clip(a1,.5,2.)
w1all*=a1[:,None,None,None]
b1all=R['beta1']-average_sum(w1all,64,stride=2)@R['m0']
padded=np.zeros_like(D['conv1_w']); padded[:,:,:,1:4]=w1all
e1bases=embed_weights(padded,G['C0'],spatial_metric(3,5,.85))
e1src=normalized_rows(e1src,G['sigma1'],R['beta1'])
e1bases=normalized_rows(e1bases,G['sigma1'],R['beta1'])
i1,M1=positive_dictionary(e1src,e1bases,16,v1,'c1')
mu1=R['m1'][i1]
C1new=G['C1'][np.ix_(i1,i1)]

# Second convolution: merge incoming channels, resize, and preserve weight-metric scale.
w2all=np.einsum('oihw,ik->okhw',D['conv2_w'],M1,optimize=True)
w2all=project_kernel(w2all,[-2,-1,0,1,2],[-1,0,1],rho=.65,moment=.5)
e2src=embed_weights(D['conv2_w'],G['C1'],spatial_metric(5,3,.65))
e2new=embed_weights(w2all,C1new,spatial_metric(3,3,.65))
a2=np.linalg.norm(e2src,axis=1)/np.maximum(np.linalg.norm(e2new,axis=1),1e-10)
a2=np.clip(a2,.5,3.)
w2all*=a2[:,None,None,None]
b2all=R['beta2']-average_sum(w2all,32,stride=2)@mu1
e2new=embed_weights(w2all,C1new,spatial_metric(3,3,.65))
e2dict=normalized_rows(e2new,G['sigma2'],R['beta2'])
i2,M2=positive_dictionary(e2dict,e2dict,32,v2,'c2')
mu2=R['m2'][i2]
C2new=G['C2'][np.ix_(i2,i2)]

# Third convolution: affine average-pool stencil plus an analytic positive pool offset.
w3mixed=np.einsum('oihw,ik->okhw',D['conv3_w'],M2,optimize=True)
wide=np.zeros((96,32,6,6))
for dy in [0,1]:
    for dx in [0,1]:
        wide[:,:,dy:dy+5:2,dx:dx+5:2]+=.25*w3mixed
w3all=project_kernel(wide,np.arange(6)-2,np.arange(6)-2,rho=.55,moment=.35)
e3src=embed_weights(D['conv3_w'],G['C2'],spatial_metric(3,3,.55,dilation=2))
e3new=embed_weights(w3all,C2new,spatial_metric(3,3,.55))
a3=np.linalg.norm(e3src,axis=1)/np.maximum(np.linalg.norm(e3new,axis=1),1e-10)
a3=np.clip(a3,.5,4.)
w3all*=a3[:,None,None,None]
pool_beta=mean_parameter(R['m3'],G['sigma3'])
b3all=pool_beta-average_sum(w3all,16,stride=2)@mu2
e3new=embed_weights(w3all,C2new,spatial_metric(3,3,.55))
e3dict=normalized_rows(e3new,G['sigma3'],pool_beta)
i3,M3=positive_dictionary(e3dict,e3dict,48,v3,'c3')
mu3=R['m3'][i3]
C3new=angular_metric(e3new[i3],scalar_relu_sd(pool_beta[i3],G['sigma3'][i3]))

# Compose the source coefficient bank with the channel merge.
K=np.einsum('oihw,ik->okhw',G['K'],M3,optimize=True)
A=K.transpose(0,2,3,1).reshape(-1,48)
L=psqrt(C3new); Linv=psqrt(C3new,inverse=True)
F=A@L
anchor=(1/np.maximum(mu3,.05))@L
anchor/=np.linalg.norm(anchor)
Fres=F-(F@anchor)[:,None]*anchor
row_importance=np.repeat(np.sqrt(vhead/np.mean(vhead)),64)
_,sing,Vt=np.linalg.svd(Fres*row_importance[:,None],full_matrices=False)
V=np.vstack([anchor,Vt[:15]])
B=V@Linv
Q=F@V.T
shift=np.maximum(0,np.max(-B[1:]/B[0],axis=1))+1e-8
B[1:]+=shift[:,None]*B[0]
Q[:,0]-=Q[:,1:]@shift
normalizer=B@mu3
B/=normalizer[:,None]
Q*=normalizer[None,:]
Kapprox=(Q@B).reshape(128,8,8,48).transpose(0,3,1,2)
factor_error=np.linalg.norm((A-Q@B)@L)**2/np.linalg.norm(A@L)**2
print("c4 nonnegative factorization error",round(float(factor_error),6),
      "minimum weight",float(B.min()))
full_f1=Q.reshape(128,8,8,16).transpose(0,3,1,2)
full_b1=G['head_center']-full_f1.sum((1,2,3))
head_embedding=embed_weights(Kapprox,C3new,spatial_metric(8,8,.45))
head_sd=np.linalg.norm(head_embedding,axis=1)
head_dict=np.c_[head_embedding,G['head_center']]
ih,Mh=positive_dictionary(head_dict,head_dict,48,vhead,'head')
head_mu=relu_gaussian_mean(G['head_center'],head_sd)
readout=D['fc2_w'][D['subset'].astype(int)].copy()
readout-=readout.mean(axis=0,keepdims=True)
readout_bias=D['fc2_b'][D['subset'].astype(int)].copy()
readout_bias-=readout_bias.mean()
f2w=readout@Mh
f2b=readout_bias+readout@(head_mu-Mh@head_mu[ih])

answer=dict(c1_w=w1all[i1],c1_b=b1all[i1],
            c2_w=w2all[i2],c2_b=b2all[i2],
            c3_w=w3all[i3],c3_b=b3all[i3],
            c4_w=B[:,:,None,None],c4_b=np.zeros(16),
            f1_w=full_f1[ih].reshape(48,1024),f1_b=full_b1[ih],
            f2_w=f2w,f2_b=f2b)
answer={k:np.asarray(v,dtype=np.float64) for k,v in answer.items()}
assert sum(x.size for x in answer.values())==69434
assert all(np.all(np.isfinite(v)) for v in answer.values())
np.savez('/work/answer.npz',**answer)
audit.update(C1new=C1new,C2new=C2new,C3new=C3new,mu1=mu1,mu2=mu2,mu3=mu3,
             full_f1=full_f1,full_b1=full_b1,head_sd=head_sd,head_mu=head_mu,
             c4_factor_error=np.array(factor_error),a1=a1,a2=a2,a3=a3,
             pool_beta=pool_beta,Kapprox=Kapprox)
np.savez('/work/construction_audit.npz',**audit)
for name,a in [('kernel scale c1',a1),('kernel scale c2',a2),('kernel scale c3',a3),
               ('head weight scales',head_sd)]:
    print(name,np.round(np.quantile(a,[0,.25,.5,.75,1]),3))
for k,v in answer.items():
    print(k,v.shape,'norm',round(float(np.linalg.norm(v)),4),'maxabs',round(float(np.max(abs(v))),4))
print("Wrote /work/answer.npz")
