# WHY: Build three stated weight-only designs and compare their coefficient geometry, not network behavior.
import numpy as np
z=np.load("/work/source_weights.npz")
w=z["conv1_w"]
b=z["conv1_b"]
coords=np.array([(y,x) for y in [-1,0,1] for x in [-2,-1,0,1,2]])
dist=np.linalg.norm(coords[:,None]-coords[None,:],axis=-1)
# Exact padding coverage of each kernel-coordinate pair over the 32x32 output grid.
grid=np.array([(y,x) for y in range(0,64,2) for x in range(0,64,2)])
valid=np.all((grid[:,None,:]+coords[None,:,:]>=0)&(grid[:,None,:]+coords[None,:,:]<64),axis=2)
coverage=valid.astype(float).T@valid.astype(float)/len(grid)
rho=.94
color=(1-rho)*np.eye(3)+rho*np.ones((3,3))
sp=rho**dist*coverage
C=np.kron(color,sp)
ix=np.arange(5,10)
Ct=np.kron(color,sp[np.ix_(ix,ix)])
cross=np.kron(color,sp[:,ix])
wf=w.reshape(32,45)
projected=np.linalg.solve(Ct,(wf@cross).T).T
vsource=np.einsum("oi,ij,oj->o",wf,C,wf)
vproj=np.einsum("oi,ij,oj->o",projected,Ct,projected)
gain=np.sqrt(vsource/vproj)
calibrated=projected*gain[:,None]
summed=w.sum(axis=2).reshape(32,15)
midpoint=.5*(summed+calibrated)
cover=valid.mean(axis=0)
dcsource=(w.reshape(32,3,15)*cover[None,None,:]).sum(axis=2)
fit=np.linalg.lstsq(np.c_[np.ones(32),dcsource],b,rcond=None)[0]
mean_rgb=-fit[1:]
print("Padding-aware bias/DC fit:",fit)
print("Bias coefficient residual RMS:", np.sqrt(np.mean((np.c_[np.ones(32),dcsource]@fit-b)**2)))
print("Projection norm calibration factors:",np.round(gain,3))
w2=z["conv2_w"]
sens=np.sum(w2**2,axis=(0,2,3))
dc_sens=np.sum(w2.sum(axis=(2,3))**2,axis=0)
print("Conv2 constant-direction / total squared coefficient norms:",np.round(dc_sens/sens,3))
for name,p in [("sum",summed),("calibrated",calibrated),("midpoint",midpoint)]:
    vp=np.einsum("oi,ij,oj->o",p,Ct,p)
    dot=np.einsum("oi,ij,oj->o",wf,cross,p)
    error=vsource+vp-2*dot
    dct=(p.reshape(32,3,5)*cover[ix][None,None,:]).sum(axis=2)
    bias=b+(dcsource-dct)@mean_rgb
    np.savez("/work/"+name+".npz",conv1_w=p.reshape(32,3,1,5),conv1_b=bias)
    print("\n",name)
    print("Target/source metric norms:",np.round(np.sqrt(vp/vsource),3))
    print("Relative metric error:",np.round(error/vsource,3))
    print("Conv2-norm-weighted relative metric error:",np.sum(sens*error)/np.sum(sens*vsource))
    print("RMS relative norm change:",np.sqrt(np.mean((np.sqrt(vp/vsource)-1)**2)))
    print("Max bias change:",np.max(np.abs(bias-b)))
np.savez("/work/design_analysis.npz",metric=C,target_metric=Ct,cross_metric=cross,
         source_metric_norms=np.sqrt(vsource),mean_rgb=mean_rgb,
         calibration_gains=gain)
