# WHY: Refine the three early channel dictionaries by clustering weight directions only, then rebuild and compare tensor-reconstruction errors.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import sys, shutil
sys.path.insert(0,'/work')
import numpy as np
from weight_utils import *
from scipy.optimize import nnls
from scipy.linalg import solve_triangular
shutil.copy('/work/answer.npz','/work/candidate_pixel_medoids.npz')
old_audit=np.load('/work/audit_pixel.npz')
init_indices={n:old_audit[n+'_index'].copy() for n in ['c1','c2','c3']}

helpers=r'''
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
'''
s=open('/work/build_pixel_candidate.py').read()
insert=s.index('# Subset-specific')
s=s[:insert]+helpers+'\n'+s[insert:]
start=s.index('# First convolution:')
end=s.index('# Compose the source coefficient bank')
new=r'''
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

'''
s=s[:start]+new+s[end:]
init_text="INIT="+repr({k:v.tolist() for k,v in init_indices.items()})+"\n"
s=init_text+s
open('/work/build_prototype_candidate.py','w').write(s)
exec(compile(s,'/work/build_prototype_candidate.py','exec'))
shutil.copy('/work/answer.npz','/work/candidate_prototypes.npz')
shutil.copy('/work/construction_audit.npz','/work/audit_prototypes.npz')
