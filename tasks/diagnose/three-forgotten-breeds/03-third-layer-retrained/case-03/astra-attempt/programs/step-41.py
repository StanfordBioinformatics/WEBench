# WHY: Assess robustness of the weight-only folded-offset diagnostic over a fixed set of covariance assumptions.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr
from numpy.polynomial.hermite import hermgauss
from scipy.stats import rankdata
w=np.load("/work/weights.npz")
B2=w["conv2_w"].sum((2,3))
mu1=lsq_linear(np.vstack([B2,.1*np.eye(32)]),
              np.r_[-w["conv2_b"],np.full(32,.03)],bounds=(.01,4.)).x
beta2=w["conv2_b"]+B2@mu1
flat1=w["conv1_w"].reshape(32,3,15)
A2=w["conv2_w"].reshape(64,-1); A3=w["conv3_w"].reshape(96,64,9)
coords=np.array([(y,x) for y in range(5) for x in range(3)])
fc=np.array([(y,x) for y in range(3) for x in range(5)])
scoords=np.array([(2*y,2*x) for y in range(3) for x in range(3)])
sp=np.load("/work/spatial_directions.npz")
means=np.load("/work/folded_mean_estimates.npz")
gh,gw=hermgauss(24); zz=gh*np.sqrt(2); ww=gw/np.sqrt(np.pi)
grid=np.linspace(-7,7,241); dg=grid[1]-grid[0]
dens=4*ndtr(grid)**3*np.exp(-grid*grid/2)/np.sqrt(2*np.pi)*dg
scores=[]; meta=[]
for length in [.3,1.,2.,4.]:
    cc=np.full((3,3),.75); np.fill_diagonal(cc,1.)
    covs={}
    for dy in range(-4,5):
      for dx in range(-2,3):
        delta=fc[:,None,:]-fc[None,:,:]+np.array([2*dy,2*dx])
        pc=np.exp(-np.sum(delta**2,axis=2)/(2*length**2))
        covs[dy,dx]=np.einsum("aci,cd,ij,bdj->ab",flat1,cc,pc,flat1,optimize=True)
    sd=np.sqrt(np.maximum(1e-15,np.diag(covs[0,0])))
    C1=np.empty((32,15,32,15))
    for p,cp in enumerate(coords):
      for q,cq in enumerate(coords):
        rho=np.clip(covs[tuple(cp-cq)]/np.outer(sd,sd),-1,1)
        C1[:,p,:,q]=np.outer(mu1,mu1)*(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1)
    Cp=A2@C1.reshape(480,480)@A2.T
    sd2=np.sqrt(np.maximum(1e-15,np.diag(Cp)))
    t=beta2/sd2
    mu2=sd2*np.exp(-t*t/2)/np.sqrt(2*np.pi)+beta2*ndtr(t)
    rho2=np.clip(Cp/np.outer(sd2,sd2),-1,1)
    C2=np.outer(mu2,mu2)*(np.sqrt(np.maximum(0,1-rho2*rho2))+(np.pi-np.arccos(rho2))*rho2-1)
    center=w["conv3_b"]+np.einsum("ois,i->o",A3,mu2)
    for spatial in [0.,1.5,3.]:
        if spatial==0: CS=np.eye(9)
        else: CS=np.exp(-np.sum((scoords[:,None,:]-scoords[None,:,:])**2,axis=2)/(2*spatial**2))
        var=np.einsum("ois,ij,st,ojt->o",A3,C2,CS,A3,optimize=True)
        for scale in [1.,2.]:
          sd3=np.sqrt(np.maximum(var,1e-12))*scale
          for poolcorr in [0.,.5,.9]:
            shift=np.sqrt(poolcorr)*zz[:,None]+np.sqrt(1-poolcorr)*grid[None,:]
            moment=np.einsum("oab,a,b->o",np.maximum(center[:,None,None]+sd3[:,None,None]*shift,0),ww,dens)
            for oldreg in [.03,.1,.3]:
              diff=np.log((moment+.03)/(means[f"mean3_{oldreg}"]+.03))
              for anchor in sp.files:
                score=sp[anchor]@diff
                score=(score-score.mean())/(score.std()+1e-12)
                scores.append(score)
                meta.append((length,spatial,scale,poolcorr,oldreg,anchor))
scores=np.array(scores)
print("Number of fixed diagnostics:",len(scores))
print("Class: mean z, median z, mean rank (1=lowest), fraction among lowest 3")
ranks=np.array([rankdata(s) for s in scores])
for j in range(16):
    print(j, np.round([scores[:,j].mean(),np.median(scores[:,j]),ranks[:,j].mean(),np.mean(ranks[:,j]<=3)],3))
for length in [.3,1.,2.,4.]:
    keep=np.array([m[0]==length for m in meta])
    print("length",length,"mean z",np.round(scores[keep].mean(0),2))
np.savez("/work/moment_ensemble.npz",scores=scores,ranks=ranks,meta=np.array(meta,dtype=str))
