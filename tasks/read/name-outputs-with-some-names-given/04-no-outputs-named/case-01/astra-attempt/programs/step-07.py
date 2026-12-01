# WHY: Solve least-squares systems between weight tensors and bias tensors.
# The solutions are algebraic centering coefficients, not network activations.
import numpy as np
from scipy.optimize import lsq_linear
np.set_printoptions(precision=3,suppress=True,linewidth=180)
def spatial_mean_matrix(w,hw,stride,pad,dil=(1,1),groups=1):
    oc,icg,kh,kw=w.shape
    ih,iw=hw
    oh=(ih+2*pad[0]-dil[0]*(kh-1)-1)//stride[0]+1
    ow=(iw+2*pad[1]-dil[1]*(kw-1)-1)//stride[1]+1
    cov=np.zeros((kh,kw))
    for ky in range(kh):
        yy=np.arange(oh)*stride[0]-pad[0]+ky*dil[0]
        for kx in range(kw):
            xx=np.arange(ow)*stride[1]-pad[1]+kx*dil[1]
            cov[ky,kx]=np.mean((yy>=0)&(yy<ih))*np.mean((xx>=0)&(xx<iw))
    a=(w*cov).sum((2,3))
    if groups>1:
        b=np.zeros((oc,icg*groups)); ocg=oc//groups
        for g in range(groups): b[g*ocg:(g+1)*ocg,g*icg:(g+1)*icg]=a[g*ocg:(g+1)*ocg]
        a=b
    return a
cfg={1:((64,64),(2,2),(1,2),(1,1),1),
     2:((32,32),(2,2),(2,1),(1,1),1),
     3:((16,16),(1,1),(2,2),(2,2),1),
     4:((8,8),(1,1),(1,1),(1,1),4),
     5:((8,8),(1,1),(0,3),(1,1),1),
     6:((8,8),(1,1),(3,0),(1,1),1)}
save={}
for k in range(1,7):
    m=spatial_mean_matrix(np.asarray(W[f"conv{k}_w"]),*cfg[k])
    b=np.asarray(W[f"conv{k}_b"])
    prior=np.full(m.shape[1], .4 if k!=4 else 1.)
    if k==1: prior[:]=0
    lam=.1*np.mean(np.sum(m*m,axis=0))
    aug=np.vstack((m,np.sqrt(lam)*np.eye(m.shape[1])))
    target=np.concatenate((-b,np.sqrt(lam)*prior))
    coef=np.linalg.lstsq(aug,target,rcond=None)[0]
    if k>1:
        coef=lsq_linear(aug,target,bounds=(0,np.inf),tol=1e-10).x
    residual=m@coef+b
    print("Layer",k,"coefficient range/mean",np.round([coef.min(),coef.max(),coef.mean()],3),
          "bias residual RMS",round(float(np.sqrt(np.mean(residual**2))),3),
          "bias RMS",round(float(np.sqrt(np.mean(b*b))),3))
    print("coefficients:",coef)
    save[f"m{k}"]=m
    save[f"coef{k}"]=coef
    save[f"residual{k}"]=residual
np.savez("/work/bias_tensor_systems.npz",**save)
