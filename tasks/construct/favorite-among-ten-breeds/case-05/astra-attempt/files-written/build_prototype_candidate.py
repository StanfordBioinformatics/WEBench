INIT={'c1': [10, 15, 24, 23, 11, 20, 3, 12, 16, 22, 28, 31, 17, 29, 8, 4], 'c2': [44, 9, 4, 20, 14, 33, 26, 23, 27, 58, 54, 39, 43, 5, 7, 50, 1, 63, 32, 19, 61, 0, 46, 45, 25, 36, 28, 47, 55, 2, 49, 8], 'c3': [49, 93, 43, 73, 10, 71, 3, 13, 44, 39, 40, 81, 33, 84, 19, 27, 58, 77, 82, 57, 50, 14, 72, 22, 21, 89, 4, 6, 45, 23, 12, 85, 31, 28, 74, 80, 2, 1, 0, 30, 9, 48, 79, 69, 29, 25, 24, 47]}

import sys, numpy as np
sys.path.insert(0,'/work')
from weight_utils import *
from scipy.optimize import nnls
from scipy.linalg import solve_triangular

D=np.load('/work/source_weights.npz')
R=np.load('/work/normalization_directions.npz')
G=np.load('/work/weight_geometry_pixel.npz')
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


def prototype_bank(weights,beta,sigma,importance,initial,embed,label):
    E=embed(weights)
    physical_norm=np.maximum(np.linalg.norm(E,axis=1),1e-12)
    t=beta/sigma
    U=np.c_[E/physical_norm[:,None],t]
    U/=np.linalg.norm(U,axis=1,keepdims=True)
    unit_weights=weights/physical_norm[:,None,None,None]
    iw=importance*sigma*sigma*(1+t*t)
    pw=weights[initial].copy()
    ps=sigma[initial].copy()
    pb=beta[initial].copy()
    previous=None
    for iteration in range(40):
        Ep=embed(pw)
        Up=np.c_[Ep/np.maximum(np.linalg.norm(Ep,axis=1,keepdims=True),1e-12),pb/ps]
        Up/=np.linalg.norm(Up,axis=1,keepdims=True)
        similarity=U@Up.T
        assignment=np.argmax(similarity,axis=1)
        if previous is not None and np.array_equal(previous,assignment):
            break
        previous=assignment.copy()
        for j in range(len(initial)):
            members=np.where(assignment==j)[0]
            if not len(members):
                far=np.argmax(iw*(1-np.max(similarity,axis=1)))
                pw[j]=weights[far]; ps[j]=sigma[far]; pb[j]=beta[far]
                continue
            z=iw[members]; z=z/z.sum()
            direction=np.einsum('i,iohw->ohw',z,unit_weights[members])
            dn=float(np.linalg.norm(embed(direction[None])[0]))
            new_norm=float(z@physical_norm[members])
            pw[j]=direction*(new_norm/max(dn,1e-12))
            ps[j]=float(z@sigma[members])
            pb[j]=ps[j]*float(z@t[members])
    print(label,"prototype cluster sizes",np.bincount(assignment,minlength=len(initial)).tolist())
    return pw,pb,ps

def fixed_positive(source,bases,importance,label):
    sn=np.linalg.norm(source,axis=1); bn=np.linalg.norm(bases,axis=1)
    S=np.c_[source,1.5*sn]; B=np.c_[bases,1.5*bn]
    gram=B@B.T
    ridge=1e-8*np.mean(np.diag(gram))
    L=np.linalg.cholesky(gram+ridge*np.eye(len(B)))
    rhs=solve_triangular(L,(S@B.T).T,lower=True)
    M=np.array([nnls(L.T,rhs[:,i],maxiter=20*len(B))[0] for i in range(len(S))])
    err=np.sum(importance[:,None]*(source-M@bases)**2)/np.sum(importance[:,None]*source**2)
    budget=M@bn/np.maximum(sn,1e-12)
    print(label,"prototype unlifted weight error",round(float(err),5),
          "norm budgets",np.round(np.quantile(budget,[0,.5,1]),3))
    audit[label+'_merge']=M
    audit[label+'_index']=np.arange(len(B))
    audit[label+'_raw_weight_error']=np.array(err)
    audit[label+'_norm_budget']=budget
    return M

# Subset-specific, weight-path importance.
vhead=G['importance_head']
v3=np.einsum('oihw,o->i',G['K']**2,vhead)
v3/=v3.mean()
v3=.75*v3+.25*G['importance_3']
v2=np.sum(D['conv3_w']**2,axis=(2,3)).T@v3
v2/=v2.mean()
v1=np.sum(D['conv2_w']**2,axis=(2,3)).T@v2
v1/=v1.mean()



# First-layer prototypes, clustered in the inferred pixel weight metric.
PD=np.load('/work/c1_metric_design.npz')
w1pre=PD['w_all'].copy()
a1=PD['scale'].copy()
def embed1(w):
    padded=np.zeros((len(w),3,3,5)); padded[:,:,:,1:4]=w
    return padded.reshape(len(w),-1)@psqrt(PD['metric'])
w1all,beta1p,sigma1p=prototype_bank(w1pre,R['beta1'],G['sigma1'],v1,
                                  INIT['c1'],embed1,'c1')
E1source=normalized_rows(PD['source_embedding'],G['sigma1'],R['beta1'])
E1proto=normalized_rows(embed1(w1all),sigma1p,beta1p)
M1=fixed_positive(E1source,E1proto,v1,'c1')
mu1=relu_gaussian_mean(beta1p,sigma1p)
b1all=beta1p-average_sum(w1all,64,stride=2)@R['m0']
C1new=angular_metric(embed1(w1all),scalar_relu_sd(beta1p,sigma1p))
i1=np.arange(16)

# Second-layer prototypes.
w2pre=np.einsum('oihw,ik->okhw',D['conv2_w'],M1,optimize=True)
w2pre=project_kernel(w2pre,[-2,-1,0,1,2],[-1,0,1],rho=.65,moment=.5)
E2source=embed_weights(D['conv2_w'],G['C1'],spatial_metric(5,3,.65))
def embed2(w): return embed_weights(w,C1new,spatial_metric(3,3,.65))
a2=np.clip(np.linalg.norm(E2source,axis=1)/np.maximum(np.linalg.norm(embed2(w2pre),axis=1),1e-10),.5,3.)
w2pre*=a2[:,None,None,None]
w2all,beta2p,sigma2p=prototype_bank(w2pre,R['beta2'],G['sigma2'],v2,
                                  INIT['c2'],embed2,'c2')
E2dict=normalized_rows(embed2(w2pre),G['sigma2'],R['beta2'])
E2proto=normalized_rows(embed2(w2all),sigma2p,beta2p)
M2=fixed_positive(E2dict,E2proto,v2,'c2')
mu2=relu_gaussian_mean(beta2p,sigma2p)
b2all=beta2p-average_sum(w2all,32,stride=2)@mu1
C2new=angular_metric(embed2(w2all),scalar_relu_sd(beta2p,sigma2p))
i2=np.arange(32)

# Third-layer prototypes with the stated positive max-pool replacement offset.
w3mixed=np.einsum('oihw,ik->okhw',D['conv3_w'],M2,optimize=True)
wide=np.zeros((96,32,6,6))
for dy in [0,1]:
    for dx in [0,1]:
        wide[:,:,dy:dy+5:2,dx:dx+5:2]+=.25*w3mixed
w3pre=project_kernel(wide,np.arange(6)-2,np.arange(6)-2,rho=.55,moment=.35)
E3source=embed_weights(D['conv3_w'],G['C2'],spatial_metric(3,3,.55,dilation=2))
def embed3(w): return embed_weights(w,C2new,spatial_metric(3,3,.55))
a3=np.clip(np.linalg.norm(E3source,axis=1)/np.maximum(np.linalg.norm(embed3(w3pre),axis=1),1e-10),.5,4.)
w3pre*=a3[:,None,None,None]
pool_beta=mean_parameter(R['m3'],G['sigma3'])
w3all,beta3p,sigma3p=prototype_bank(w3pre,pool_beta,G['sigma3'],v3,
                                  INIT['c3'],embed3,'c3')
E3dict=normalized_rows(embed3(w3pre),G['sigma3'],pool_beta)
E3proto=normalized_rows(embed3(w3all),sigma3p,beta3p)
M3=fixed_positive(E3dict,E3proto,v3,'c3')
mu3=relu_gaussian_mean(beta3p,sigma3p)
b3all=beta3p-average_sum(w3all,16,stride=2)@mu2
C3new=angular_metric(embed3(w3all),scalar_relu_sd(beta3p,sigma3p))
i3=np.arange(48)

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
