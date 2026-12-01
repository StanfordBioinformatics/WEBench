# WHY: Derive a colour-aware affine inverse from analytic camera moments, without image samples or neural-network evaluations.
import numpy as np
S=np.load("/work/source_arrays.npz")
D=np.load("/work/operator_design.npz")
A=S["cam_gain"][0]*S["cam_mix"]
g=S["cam_gamma"]
colour=D["colour"]
sigx=(4/3)*float(D["blur_var"])*colour
sigz=A@sigx@A.T
r=np.sqrt(3*np.diag(sigz))/2
def pm(ex):
    return ((1+r)**(ex+1)-(1-r)**(ex+1))/(2*r*(ex+1))
mq=pm(g); vq=pm(2*g)-mq**2
j=3*(pm(g+1)-mq)/r**2
mean_t=2*(mq-1)
var_res=4*vq-j*j*np.diag(sigz)
corr=sigz/np.sqrt(np.outer(np.diag(sigz),np.diag(sigz)))
res_cov=np.sqrt(np.outer(var_res,var_res))*corr**2
forward=np.diag(j)@A
observed_cov=forward@sigx@forward.T+res_cov
cross=sigx@forward.T
P=np.linalg.solve(observed_cov,cross.T).T
e=-P@mean_t
P0=np.linalg.inv(A)@np.diag(D["gamma_slope"])
e0=np.linalg.solve(A,D["gamma_offset"])
print("effective scalar forward slopes",j)
print("scalar residual standard deviations",np.sqrt(var_res))
print("colour-aware inverse matrix\n",P)
print("independent-channel inverse matrix\n",P0)
print("colour-aware standardized RGB offset",e)
print("linear-signal retention eigenvalues",np.linalg.eigvals(P@forward))
err=P@observed_cov@P.T+sigx-P@cross.T-cross@P.T
err0=P0@observed_cov@P0.T+sigx-P0@cross.T-cross@P0.T
print("analytic normalized inverse error",np.sqrt(np.trace(err)/np.trace(sigx)))
print("independent-channel analytic normalized inverse error",np.sqrt(np.trace(err0)/np.trace(sigx)))
p=np.linspace(0,1,11)
u=.5+A.sum(axis=1)[:,None]*(p[None,:]-.5)
t=2*((2*u)**g[:,None]-1)
for label,Q,d in [("independent-channel",P0,e0),("colour-aware",P,e)]:
    phat=.5+.25*(Q@t+d[:,None])
    print(label,"neutral-axis RGB errors\n",np.round(phat-p[None,:],4))
np.savez("/work/colour_inverse.npz",matrix=P,offset=e,
         observed_cov=observed_cov,cross=cross,sigx=sigx,mean_t=mean_t,
         original_matrix=P0,original_offset=e0)
