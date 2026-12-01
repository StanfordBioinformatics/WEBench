# WHY: Build the final analytic first-layer camera correction using only
# supplied weights, camera equations, and the weight-derived kernel metric.
# This code does not execute any network.
import math
import numpy as np
from scipy.ndimage import convolve1d
from scipy.linalg import solve

s=np.load("/work/source_arrays.npz")
metric=np.load("/work/final_metric.npz")
C=metric["C"]
mu=metric["mu"]
alpha=float(metric["alpha"])
A=s["cam_gain"][0]*s["cam_mix"]
gamma=s["cam_gamma"]
blur=s["cam_blur"]
noise_a=s["cam_noise"][0]**2+.5*s["cam_noise"][1]**2
noise_b=s["cam_noise"][1]**2
K=s["conv1_w"].reshape(32,45)

# Prescribed spectral kernel metric, refined solely from weight norms.
n=256
f=np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij")
P=(fx*fx+fy*fy+(1/128)**2)**(-alpha)
P/=P.mean()
r=np.fft.ifft2(P).real
axis=np.arange(64)
dif=(axis[:,None]-axis[None,:])%n
R=r[dif[:,None,:,None],dif[None,:,None,:]]
Rb=convolve1d(R,blur,axis=0,mode="mirror")
Rb=convolve1d(Rb,blur,axis=1,mode="mirror")
Rbb=convolve1d(Rb,blur,axis=2,mode="mirror")
Rbb=convolve1d(Rbb,blur,axis=3,mode="mirror")
blur_energy=np.diag(Rbb.reshape(4096,4096)).mean()

# Camera response coefficients from bounded scalar moments.
# Beta marginals respect the camera's exact clean-signal range.
mean_delta=.25*(A@mu)
signal_var=np.diag(A@C@A.T)*blur_energy/16
radius=.5*A.sum(axis=1)
m=.5+mean_delta/(2*radius)
v=signal_var/(4*radius*radius)
concentration=m*(1-m)/v-1
ba=m*concentration
bb=(1-m)*concentration
assert np.all(ba>0) and np.all(bb>0)
order_max=40
moment=np.zeros((order_max+3,3))
scaled=np.zeros_like(moment)
scaled[0]=1
scaled[1]=(ba-bb)/(ba+bb)
for j in range(1,order_max+2):
    scaled[j+1]=((ba-bb)*scaled[j]+j*scaled[j-1])/(ba+bb+j)
for j in range(order_max+3):
    moment[j]=scaled[j]*radius**j
assert np.max(np.abs(moment[1]-mean_delta))<1e-12
assert np.max(np.abs(moment[2]-moment[1]**2-signal_var))<1e-12

# Analytic moments after heteroscedastic Gaussian sensor noise.
noisy_moment=np.zeros((order_max+1,3))
cross_moment=np.zeros_like(noisy_moment)
for j in range(order_max+1):
    for k in range(j//2+1):
        double_factorial=math.factorial(2*k)/(2**k*math.factorial(k))
        lead=math.comb(j,2*k)*double_factorial
        for ell in range(k+1):
            coefficient=(lead*math.comb(k,ell)*
                         noise_a**(k-ell)*noise_b**ell)
            power=j-2*k+ell
            noisy_moment[j]+=coefficient*moment[power]
            cross_moment[j]+=coefficient*moment[power+1]

response_mean=np.zeros(3)
response_cov=np.zeros(3)
coefficient=.5*np.ones(3)
for j in range(1,order_max+1):
    coefficient*=2*(gamma-j+1)/j
    response_mean+=coefficient*noisy_moment[j]
    response_cov+=coefficient*(cross_moment[j]-mean_delta*noisy_moment[j])
D=response_cov/signal_var
d=4*(response_mean-D*mean_delta)
T=np.diag(D)@A

# Sensor noise after the response, using its mean-square Jacobian.
coefficient=gamma**2
response_noise=np.zeros(3)
power=2*gamma-2
for j in range(order_max+1):
    if j:
        coefficient*=2*(power-j+1)/j
    response_noise+=coefficient*(noise_a*moment[j]+noise_b*moment[j+1])
N=np.diag(16*response_noise)
assert np.all(response_noise>0)

# Exact averaging of finite-image linear operator coefficients, with reflected
# camera blur and zero-padded source/candidate convolution.
coords=np.array([(i,j) for i in range(-1,2) for j in range(-2,3)])
centers=np.array([(i,j) for i in range(0,64,2) for j in range(0,64,2)])
loc=centers[:,None,:]+coords[None,:,:]
mask=np.all((loc>=0)&(loc<64),axis=2)
clipped=np.clip(loc,0,63)
ind=64*clipped[:,:,0]+clipped[:,:,1]
pairmask=mask[:,:,None]*mask[:,None,:]
def patch_average(matrix):
    matrix=matrix.reshape(4096,4096)
    return (matrix[ind[:,:,None],ind[:,None,:]]*pairmask).mean(0)
Sx=patch_average(R)
Sbx=patch_average(Rb)
Sbb=patch_average(Rbb)
coverage=mask.mean(0)
centered_mask=mask.astype(float)-coverage
Mcov=centered_mask.T@centered_mask/len(mask)
camera_center=T@mu+d
Gx=np.kron(C,Sx)+np.kron(np.outer(mu,mu),Mcov)
Gy=(np.kron(T@C@T.T,Sbb)+np.kron(N,np.diag(coverage))+
    np.kron(np.outer(camera_center,camera_center),Mcov))
Gyx=np.kron(T@C,Sbx)+np.kron(np.outer(camera_center,mu),Mcov)

# Constrained weight-tensor matching: preserve all constant-colour coefficients.
E=np.kron(np.eye(3),np.ones((1,15)))
target=s["conv1_w"].sum((2,3))@np.linalg.inv(T)
GE=solve(Gy,E.T,assume_a="pos")
small=E@GE
HD=(GE@solve(small,target.T,assume_a="pos")).T
unconstrained=solve(Gy,Gyx@K.T,assume_a="pos")
H=(unconstrained+GE@solve(small,target.T-E@unconstrained,assume_a="pos")).T
HA=H-HD

# Restore each source kernel's metric norm within the fixed-DC affine space.
source_norm2=np.einsum("oi,ij,oj->o",K,Gx,K)
base_norm2=np.einsum("oi,ij,oj->o",HD,Gy,HD)
ac_norm2=np.einsum("oi,ij,oj->o",HA,Gy,HA)
assert np.all(source_norm2>base_norm2) and np.all(ac_norm2>0)
restoration=np.sqrt((source_norm2-base_norm2)/ac_norm2)
H=HD+restoration[:,None]*HA
new_bias=(s["conv1_b"]+
          np.einsum("ocp,c,p->o",K.reshape(32,3,15),mu,coverage)-
          np.einsum("ocp,c,p->o",H.reshape(32,3,15),camera_center,coverage))

names=("conv1_w","conv1_b","conv2_w","conv2_b","conv3_w","conv3_b",
       "conv4_w","conv4_b","conv5_w","conv5_b","conv6_w","conv6_b",
       "attn_q","fc1_w","fc1_b","fc2_w","fc2_b")
answer={name:np.array(s[name],dtype=np.float64) for name in names}
answer["conv1_w"]=H.reshape(32,3,3,5).astype(np.float64)
answer["conv1_b"]=new_bias.astype(np.float64)
for name,a in answer.items():
    assert np.isfinite(a).all() and np.max(np.abs(a))<=1e6
    assert a.shape==s[name].shape and a.dtype==np.float64
for name in names[2:]:
    assert np.array_equal(answer[name],s[name])
np.savez("/work/answer.npz",**answer)

out_norm2=np.einsum("oi,ij,oj->o",H,Gy,H)
cross=np.einsum("oi,ij,oj->o",H,Gyx,K)
relative_error=np.sqrt(np.maximum(out_norm2+source_norm2-2*cross,0)/source_norm2)
dc_error=np.max(np.abs(H.reshape(32,3,15).sum(2)@T-s["conv1_w"].sum((2,3))))
print("Saved /work/answer.npz with",len(answer),"arrays.")
print("Reference RGB centre:",.5+.25*mu)
print("Spatial metric adjacent-pixel coefficient:",r[0,1])
print("Camera response slopes:",D)
print("Camera response offsets:",d)
print("Response-noise standard deviations:",np.sqrt(np.diag(N)))
print("DC-preserving restoration factors:",np.round(restoration,3))
print("Relative weight-operator errors:",np.round(relative_error,3))
print("Maximum constant-colour coefficient error:",dc_error)
print("Maximum kernel-norm relative error:",np.max(np.abs(out_norm2/source_norm2-1)))
print("New conv1 range:",H.min(),H.max(),"bias range:",new_bias.min(),new_bias.max())
print("All 15 later arrays are exactly unchanged.")
np.savez("/work/final_design_diagnostics.npz",D=D,d=d,T=T,N=N,C=C,mu=mu,
         alpha=alpha,restoration=restoration,relative_error=relative_error,
         source_norm2=source_norm2,out_norm2=out_norm2,dc_error=dc_error)
