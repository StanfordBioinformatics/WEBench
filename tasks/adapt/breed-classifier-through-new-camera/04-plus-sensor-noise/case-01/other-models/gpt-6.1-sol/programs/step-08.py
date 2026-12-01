# WHY: Build a weight-only analytic camera inverse, accounting for finite support, boundaries, nonlinear response, and noise.
from pathlib import Path
code = r'''
import numpy as np
from scipy.optimize import nnls
from scipy.special import roots_hermitenorm, ndtr, betaincinv

D=np.load('/work/source_arrays.npz')
names=['conv1_w','conv1_b','conv2_w','conv2_b','conv3_w','conv3_b',
       'conv4_w','conv4_b','conv5_w','conv5_b','conv6_w','conv6_b',
       'attn_q','fc1_w','fc1_b','fc2_w','fc2_b']
w=D['conv1_w'].reshape(32,45)
blur=D['cam_blur']
A=D['cam_gain'][0]*D['cam_mix']
centers=2*np.arange(32)
offsets_y=np.arange(-1,2)
offsets_x=np.arange(-2,3)
taps=np.arange(-5,6)

def reflect(i):
    j=np.mod(i,126)
    return np.minimum(j,126-j)

def axis_masks(offsets):
    p=centers[:,None]+offsets[None,:]
    valid=(p>=0)&(p<64)
    return valid.mean(0),np.einsum('ni,nj->ij',valid.astype(float),valid.astype(float))/32

py,jy=axis_masks(offsets_y)
px,jx=axis_masks(offsets_x)
pmask=np.kron(py,px)
jmask=np.kron(jy,jx)
cmask=jmask-np.outer(pmask,pmask)
mean_sums=(w.reshape(32,3,15)*pmask).sum(2)
mu=np.linalg.lstsq(mean_sums,-D['conv1_b'],rcond=None)[0]

def axis_cov(offsets,ell):
    p=centers[:,None]+offsets[None,:]
    valid=((p>=0)&(p<64)).astype(float)
    vpair=valid[:,:,None]*valid[:,None,:]
    pr=reflect(p[:,:,None]+taps[None,None,:])
    def kernel(d):
        return (d==0).astype(float) if ell==0 else np.exp(-d*d/(2*ell**2))
    s=np.mean(vpair*kernel(p[:,:,None]-p[:,None,:]),axis=0)
    cross=(kernel(p[:,:,None,None]-pr[:,None,:,:])*blur).sum(-1)
    cross=np.mean(vpair*cross,axis=0)
    bb=kernel(pr[:,:,None,:,None]-pr[:,None,:,None,:])
    bb=np.einsum('nijkl,k,l->nij',bb,blur,blur)
    bb=np.mean(vpair*bb,axis=0)
    return s,cross,bb

ells=np.array([0,.5,1,2,4,8,16,1e6])
Pl=np.ones((3,3))/3
Pc=np.eye(3)-Pl
basis=[[],[],[]]
for ell in ells:
    cy=axis_cov(offsets_y,ell)
    cx=axis_cov(offsets_x,ell)
    for color in [Pl,Pc]:
        for k in range(3):
            basis[k].append(np.kron(color,np.kron(cy[k],cx[k])))
basis=np.array(basis)
Cmean_x=np.kron(np.outer(mu,mu),cmask)
meanenergy=np.einsum('ij,jk,ik->i',w,Cmean_x,w)
E=np.einsum('oi,kij,oj->ok',w,basis[0],w)
theta,res=nnls(E,np.maximum(.01,1-meanenergy))
Cxx=np.einsum('k,kij->ij',theta,basis[0])
Cxb=np.einsum('k,kij->ij',theta,basis[1])
Cbb=np.einsum('k,kij->ij',theta,basis[2])
Ctarget=Cxx+Cmean_x
pixel_cov=np.zeros((3,3))
for i in range(len(ells)):
    pixel_cov+=theta[2*i]*Pl+theta[2*i+1]*Pc
mt=A@mu
Amat=np.kron(A,np.eye(15))
Ct=Amat@Cbb@Amat.T
Cxt=Cxb@Amat.T
mask45=np.tile(pmask,3)
joint45=np.tile(jmask,(3,3))

# Orthonormal Hermite coefficients represent scalar camera integrals,
# not any neural-network outputs or activations.
gh,gw=roots_hermitenorm(256)
gw=gw/np.sqrt(2*np.pi)
sn,sw=roots_hermitenorm(80)
sw=sw/np.sqrt(2*np.pi)
degree=40
herm=np.empty((degree+1,len(gh)))
herm[0]=1
herm[1]=gh
for k in range(1,degree):
    herm[k+1]=(gh*herm[k]-np.sqrt(k)*herm[k-1])/np.sqrt(k+1)
probs=ndtr(gh)

def scalar_model(mean_t,var_t,span,gamma=None):
    # t=4(u-.5), with u in [.5-span/2,.5+span/2].
    lower=.5-span/2
    mean_u=.5+mean_t/4
    mean01=(mean_u-lower)/span
    var01=var_t/(16*span**2)
    concentration=mean01*(1-mean01)/var01-1
    if concentration<=0:
        raise ValueError("Invalid bounded variance")
    aa=mean01*concentration
    bb=(1-mean01)*concentration
    u=lower+span*betaincinv(aa,bb,probs)
    t=4*(u-.5)
    tc=(herm*(gw*(t-mean_t))).sum(1)[1:]
    tc*=np.sqrt(var_t/np.dot(tc,tc))
    if gamma is None:
        return tc,aa,bb
    noise=np.sqrt(D['cam_noise'][0]**2+D['cam_noise'][1]**2*u)
    v=np.clip(u[:,None]+noise[:,None]*sn[None,:],0,1)
    z=2*((2*v)**gamma-1)
    ez=z@sw
    ez2=(z*z)@sw
    mz=gw@ez
    zc=(herm*(gw*(ez-mz))).sum(1)[1:]
    nvar=gw@(ez2-ez*ez)
    tail=(gw@((ez-mz)**2))-np.dot(zc,zc)
    return tc,zc,mz,nvar,aa,bb,tail

xcoeff=[]
for c in range(3):
    xc,_,_=scalar_model(mu[c],pixel_cov[c,c],1)
    xcoeff.extend([xc]*15)
xcoeff=np.array(xcoeff)
tcoeff=[]; zcoeff=[]; zmean=[]; nvar=[]; scalar_info=[]
for c in range(3):
    for j in range(15):
        i=c*15+j
        vt=Ct[i,i]/pmask[j]
        result=scalar_model(mt[c],vt,A[c].sum(),D['cam_gamma'][c])
        tc,zc,mz,nv,aa,bb,tail=result
        tcoeff.append(tc); zcoeff.append(zc)
        zmean.append(mz); nvar.append(nv)
        scalar_info.append([vt,mz,nv,aa,bb,tail])
tcoeff=np.array(tcoeff)
zcoeff=np.array(zcoeff)
zmean=np.array(zmean)
nvar=np.array(nvar)

def polynomial_cov(ca,cb,r):
    value=np.zeros_like(r)
    for k in range(degree-1,-1,-1):
        value=(value+np.outer(ca[:,k],cb[:,k]))*r
    return value

def latent_correlation(ca,cb,cov):
    lo=np.zeros_like(cov)
    hi=np.ones_like(cov)
    maximum=polynomial_cov(ca,cb,hi)
    target=np.clip(cov,0,maximum)
    maxclip=np.max(np.maximum(cov-maximum,0))
    for _ in range(42):
        mid=(lo+hi)/2
        test=polynomial_cov(ca,cb,mid)
        below=test<target
        lo=np.where(below,mid,lo)
        hi=np.where(below,hi,mid)
    return (lo+hi)/2,maxclip

Rtt,cliptt=latent_correlation(tcoeff,tcoeff,Ct/joint45)
Rxt,clipxt=latent_correlation(xcoeff,tcoeff,Cxt/joint45)
Csignal_y=joint45*polynomial_cov(zcoeff,zcoeff,Rtt)
Csignal_xy=joint45*polynomial_cov(xcoeff,zcoeff,Rxt)
Cmean_y=np.outer(zmean,zmean)*np.tile(cmask,(3,3))
Cmean_xy=np.outer(np.repeat(mu,15),zmean)*np.tile(cmask,(3,3))
Cyy=Csignal_y+np.diag(mask45*nvar)+Cmean_y
Cxy=Csignal_xy+Cmean_xy
Cyy=(Cyy+Cyy.T)/2

# Check the covariance model's consistency before applying its inverse.
residual=Ctarget-Cxy@np.linalg.solve(Cyy,Cxy.T)
print("Minimum conditional covariance eigenvalue:",np.linalg.eigvalsh((residual+residual.T)/2).min())
K0=w@Cxy@np.linalg.inv(Cyy)
target_cov=w@Ctarget@w.T
pred_cov=K0@Cyy@K0.T
target_energy=np.diag(target_cov)
pred_energy=np.diag(pred_cov)
correlation=np.sqrt(pred_energy/target_energy)
gains=np.sqrt(target_energy/pred_energy)
K=K0*gains[:,None]
mx=np.repeat(mu,15)*mask45
my=zmean*mask45
bias=D['conv1_b']+w@mx-K@my
out={name:D[name].astype(np.float64).copy() for name in names}
out['conv1_w']=K.reshape(32,3,3,5)
out['conv1_b']=bias
np.savez('/work/camera_analytic.npz',**out)
np.savez('/work/final_design_diagnostics.npz',
         mu=mu,theta=theta,pixel_cov=pixel_cov,correlation=correlation,
         gains=gains,Ctarget=Ctarget,Cyy=Cyy,Cxy=Cxy,
         pmask=pmask,scalar_info=np.array(scalar_info),K0=K0,
         xcoeff=xcoeff,tcoeff=tcoeff,zcoeff=zcoeff)
print("Weight-derived RGB center:",.5+mu/4)
print("Prior components:",np.round(theta,6))
print("Prior normalization residual RMS:",res/np.sqrt(32))
print("Pixel covariance:\n",pixel_cov)
print("Max bounded-correlation clipping:",cliptt,clipxt)
print("Max omitted scalar covariance:",np.max(np.abs(np.array(scalar_info)[:,-1])))
print("Coefficient-model correlations:",np.round(correlation,3))
print("Correlation mean:",correlation.mean())
print("First-layer weight range:",K.min(),K.max())
print("First-layer bias range:",bias.min(),bias.max())
print("Unchanged deeper arrays:",all(np.array_equal(out[n],D[n]) for n in names[2:]))
'''
Path('/work/design_camera.py').write_text(code)
exec(compile(code,'/work/design_camera.py','exec'))
