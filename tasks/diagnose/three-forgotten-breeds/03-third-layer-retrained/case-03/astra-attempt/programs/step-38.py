# WHY: Construct analytic covariance and filter-threshold diagnostics from weights and folded offsets only.
import numpy as np
from scipy.optimize import lsq_linear
from scipy.special import ndtr
from numpy.polynomial.hermite import hermgauss
w=np.load("/work/weights.npz")
B2=w["conv2_w"].sum((2,3))
R=np.vstack([B2,.1*np.eye(32)])
mu1=lsq_linear(R,np.r_[-w["conv2_b"],np.full(32,.03)],bounds=(.01,4.)).x
beta2=w["conv2_b"]+B2@mu1
K1=w["conv1_w"]; A2=w["conv2_w"].reshape(64,-1); A3=w["conv3_w"]
# Gaussian covariance of first-layer filter directions at all conv2 patch positions.
coords=np.array([(y,x) for y in range(5) for x in range(3)])
filtercoords=np.array([(y,x) for y in range(3) for x in range(5)])
flat1=K1.reshape(32,3,15)
D=np.load("/work/spatial_directions.npz")["center"]
mu3old=np.load("/work/folded_mean_estimates.npz")["mean3_0.1"]
def relu_cov_from_corr(rho,mean):
    rho=np.clip(rho,-1,1)
    return np.outer(mean,mean)*(np.sqrt(np.maximum(0,1-rho*rho))+(np.pi-np.arccos(rho))*rho-1)
results={}
for length in [.3,1.,2.,4.]:
    channelcov=np.full((3,3),.75); np.fill_diagonal(channelcov,1.)
    covs={}
    for dy in range(-4,5):
      for dx in range(-2,3):
        delta=filtercoords[:,None,:]-filtercoords[None,:,:]+np.array([2*dy,2*dx])
        pixcov=np.exp(-np.sum(delta**2,axis=2)/(2*length**2))
        C=np.einsum("aci,cd,ij,bdj->ab",flat1,channelcov,pixcov,flat1,optimize=True)
        covs[dy,dx]=C
    sd=np.sqrt(np.maximum(1e-15,np.diag(covs[0,0])))
    C1=np.empty((32,15,32,15))
    for p,cp in enumerate(coords):
      for q,cq in enumerate(coords):
        rho=covs[tuple(cp-cq)]/np.outer(sd,sd)
        C1[:,p,:,q]=relu_cov_from_corr(rho,mu1)
    C1=C1.reshape(480,480)
    Cpre2=A2@C1@A2.T
    sd2=np.sqrt(np.maximum(1e-15,np.diag(Cpre2)))
    t=beta2/sd2
    mu2=sd2*np.exp(-t*t/2)/np.sqrt(2*np.pi)+beta2*ndtr(t)
    print("pixel correlation length",length,"mu2 mean,std,range",np.round([mu2.mean(),mu2.std(),mu2.min(),mu2.max()],4))
    # Bias/mean balance is a linear statistic of conv3 coefficients.
    center=w["conv3_b"]+np.einsum("oihw,i->o",A3,mu2)
    sd3=np.sqrt(np.einsum("oihw,i->o",A3*A3,(1.46*mu2)**2)+1e-12)
    ratio=center/sd3
    # Positive-part expectation of a Gaussian filter coefficient model.
    mom=sd3*np.exp(-ratio*ratio/2)/np.sqrt(2*np.pi)+center*ndtr(ratio)
    for multiplier in [1.,2.,4.]:
        # Sensitivity to unmodelled input covariance, not calibration to observed behavior.
        s=sd3*multiplier
        gh,gw=hermgauss(36); zz=gh*np.sqrt(2); ww=gw/np.sqrt(np.pi)
        # Max-pool proxy: four Gaussian variables with correlation 0.5.
        # Integrate the independent maximum density with a fixed quadrature grid.
        grid=np.linspace(-7,7,361); step=grid[1]-grid[0]
        dens=4*ndtr(grid)**3*np.exp(-grid*grid/2)/np.sqrt(2*np.pi)*step
        shift=(zz[:,None]+grid[None,:])/np.sqrt(2)
        pooled=np.einsum("oab,a,b->o",np.maximum(center[:,None,None]+s[:,None,None]*shift,0),ww,dens)
        delta=np.log((pooled+.03)/(mu3old+.03))
        score=D@delta
        score=(score-score.mean())/score.std()
        results[f"L{length}_s{multiplier}"]=score
        print("  covariance scale",multiplier,"class log-ratio z",np.round(score,2))
np.savez("/work/moment_diagnostics.npz",**results)
