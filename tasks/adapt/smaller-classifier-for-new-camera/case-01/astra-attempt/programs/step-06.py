# WHY: Derive 3x3 camera-domain filters by regularized least squares between optical/color kernel tensors, with scalar response calibration from the camera equations.
import numpy as np
from scipy.signal import convolve2d
from scipy.integrate import quad
from scipy.special import ndtr
s=np.load("/work/source_weights.npz"); m=np.load("/work/centering.npz"); z=np.load("/work/kernel_metric.npz")
dirs=z["directions"]; scales=z["scales"]; coef=z["coefficients"]
xy=np.array([(y,x) for y in range(-7,8) for x in range(-7,8)])
d2=((xy[:,None,:]-xy[None,:,:])**2).sum(2)
C=np.zeros((3,225,3,225))
for j,v in enumerate(dirs):
    for k,ell in enumerate(scales):
        C+=coef[j,k]*np.einsum("c,d,pq->cpdq",v,v,np.exp(-d2/(2*ell**2)))
C=C.reshape(675,675)
blur=np.outer(s["cam_blur"],s["cam_blur"])
phase=np.zeros((3,3,3))
phase[0,:2,:2]=.25
phase[2,1:,1:]=.25
for a in [0,1]:
    for b in [0,1]:
        for u,v in [(0,1),(1,0)]:
            phase[1,u-a+1,v-b+1]+=.125
H=np.array([convolve2d(blur,p) for p in phase])
mix=s["cam_mix"]; gain=float(s["cam_gain"][0]); gamma=s["cam_gamma"]
rgb=(m["m0"]+2)/4
means=gain*(mix@rgb)
sensor_rows=[]
for c in range(3):
    t=np.zeros((3,15,15))
    t[:,1:14,1:14]=gain*mix[c,:,None,None]*H[c][None]/4
    sensor_rows.append(t.ravel())
sensor_rows=np.array(sensor_rows)
variances=np.einsum("cp,pq,cq->c",sensor_rows,C,sensor_rows)
qm=[]; slopes=[]; residual=[]; noise=[]
for c in range(3):
    mu=means[c]; sd=np.sqrt(variances[c]); ga=gamma[c]
    def density(t):
        return np.exp(-.5*((t-mu)/sd)**2)/(np.sqrt(2*np.pi)*sd)
    tail=ndtr((mu-1)/sd)
    e=quad(lambda t:t**ga*density(t),0,1,epsabs=1e-10)[0]+tail
    e2=quad(lambda t:t**(2*ga)*density(t),0,1,epsabs=1e-10)[0]+tail
    cross=quad(lambda t:(t-mu)*t**ga*density(t),0,1,epsabs=1e-10)[0]
    cross+=sd*np.exp(-.5*((1-mu)/sd)**2)/np.sqrt(2*np.pi)
    a=cross/variances[c]
    rv=max(0,e2-e*e-a*a*variances[c])
    nv=16*a*a*(s["cam_noise"][0]**2+s["cam_noise"][1]**2*np.clip(mu,0,1))+16/(12*255**2)
    qm.append(e); slopes.append(a); residual.append(rv); noise.append(nv)
qm=np.array(qm); slopes=np.array(slopes); noise=np.array(noise)
A=gain*slopes[:,None]*mix
u_mean=4*qm-2
offset=u_mean-A@m["m0"]
G=[]
for c in range(3):
    for y in range(3):
        for x in range(3):
            t=np.zeros((3,15,15))
            t[:,y:y+13,x:x+13]=A[c,:,None,None]*H[c][None]
            G.append(t.ravel())
G=np.array(G)
F=np.zeros((32,3,15,15))
F[:,:,6:9,5:10]=s["conv1_w"]
F=F.reshape(32,-1)
signal=G@C@G.T
# Independent sensor noise and a small regularization term stabilize inversion.
N=np.diag(np.repeat(noise+0.01*16*np.array(residual),9))
Q=signal+N
K=np.linalg.solve(Q+1e-8*np.eye(27),G@C@F.T).T
recovered=K@signal@K.T
original=F@C@F.T
frac=np.clip(np.diag(recovered)/np.diag(original),0,1)
print("camera response means",qm)
print("scalar response slopes",slopes)
print("standardized affine offset",offset)
print("camera noise variances",noise)
print("first-filter retained kernel-energy fractions",np.round(np.quantile(frac,[0,.1,.25,.5,.75,.9,1]),3))
print("camera filter norms",np.round(np.quantile(np.linalg.norm(K,axis=1),[0,.1,.5,.9,1]),3))
print("linear-kernel relative residual",np.sqrt(np.trace((F-K@G)@C@(F-K@G).T)/np.trace(original)))
np.savez("/work/camera_projection.npz",filters=K.reshape(32,3,3,3),metric=Q,
         signal_metric=signal,original_gram=original,recovered_gram=recovered,
         affine=A,offset=offset,camera_mean=u_mean,retained_fraction=frac)
