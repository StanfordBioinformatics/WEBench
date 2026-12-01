# WHY: Calculate the positional front end's analytic covariance metric from its weights and biases, without evaluating images.
import numpy as np, sys
from scipy.special import ndtr,eval_hermitenorm,factorial
sys.path.insert(0,"/work")
from weight_design import spatial_cov,rcov,rstats
c=np.load("/work/weight_calibration.npz");f=np.load("/work/position_front.npz")
patch=np.array([(r,s) for r in range(8) for s in range(8)])
E=f["Ef"];M=f["Mf"];sig=f["sigM"];b=f["beta_pos"]
a=b/sig[None,:];phi=np.exp(-a*a/2)/np.sqrt(2*np.pi)
coef=[sig[None,:]*ndtr(a)]
for n in range(2,19):
    coef.append(sig[None,:]*phi*eval_hermitenorm(n-2,-a)/np.sqrt(factorial(n)))
coef=np.array(coef)
Covg=np.zeros((128,128));Cu0=np.zeros_like(Covg)
for dr in range(-7,8):
    for dc in range(-7,8):
        S=spatial_cov(patch,patch+np.array([8*dr,8*dc]),c)
        Ct=rcov(E@S@E.T,f["betaE"],f["sigE"],dr==0 and dc==0)
        pre=M@Ct@M.T
        rho=np.clip(pre/np.outer(sig,sig),-1,1)
        left=[];right=[]
        for r in range(8):
            for s in range(8):
                if 0<=r+dr<8 and 0<=s+dc<8:
                    left.append(8*r+s);right.append(8*(r+dr)+s+dc)
        power=np.ones_like(rho)
        block=np.zeros_like(rho)
        for n in range(18):
            power*=rho
            block+=(coef[n,left].T@coef[n,right])*power
        Covg+=block/4096
        if dr==0 and dc==0:Cu0=block/64
exact_var=np.array([rstats(bb,sig)[1] for bb in b]).mean(0)
delta=exact_var-np.diag(Cu0)
Cu0+=np.diag(delta);Covg+=np.diag(delta/64)
Covg=(Covg+Covg.T)/2
ev,Q=np.linalg.eigh(Covg);Covg=(Q*np.maximum(ev,1e-9))@Q.T
metric=Covg+0.05*Cu0
decoded=f["decode"]@metric@f["decode"].T
np.savez("/work/position_metric.npz",Covg=Covg,Cu0=Cu0,metricg=metric,Cdecoded=decoded)
print("position-aware pooled standard deviations:",np.quantile(np.sqrt(np.diag(Covg)),[0,.25,.5,.75,1]))
print("decoded standard deviations:",np.quantile(np.sqrt(np.diag(decoded)),[0,.25,.5,.75,1]))
print("metric eigenvalue range:",np.linalg.eigvalsh(metric)[[0,-1]])
