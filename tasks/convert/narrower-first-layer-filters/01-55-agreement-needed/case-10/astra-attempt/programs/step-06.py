# WHY: Construct the final first layer by a weight-only, sum-preserving spectral projection and norm restoration.
import numpy as np

D=np.load("/work/source_weights.npz")
G=np.load("/work/kernel_geometry.npz")
source=D["conv1_w"].reshape(32,45)
pos=G["pos"]
mask=G["padding_mask"]
spatial_keep=np.flatnonzero(np.abs(pos[:,1])<=1)
keep=np.concatenate([15*c+spatial_keep for c in range(3)])

n=256
freq=2*np.pi*np.fft.fftfreq(n)
lap=4*np.sin(freq[:,None]/2)**2+4*np.sin(freq[None,:]/2)**2
delta=pos[:,None,:]-pos[None,:,:]

# These span several smooth spectral shapes supported by the weight-norm inspection.
models=[
    (1.4,0.7,1/16,0.90),
    (1.5,0.4,1/16,0.90),
    (1.6,0.4,1/16,0.95),
    (1.2,0.7,1/64,0.95),
]
K=np.zeros((45,45),dtype=np.float64)
K_interior=np.zeros_like(K)
for alpha,blur,mass,rho in models:
    spectrum=(lap+mass*mass)**(-alpha)*np.exp(-blur*blur*lap)
    r=np.fft.ifft2(spectrum).real
    C=r[delta[:,:,0]%n,delta[:,:,1]%n]/r[0,0]
    color=rho*np.ones((3,3))+(1-rho)*np.eye(3)
    K+=np.kron(color,C*mask)/len(models)
    K_interior+=np.kron(color,C)/len(models)

A=K[np.ix_(keep,keep)]
B=K[np.ix_(keep,np.arange(45))]
L=np.kron(np.eye(3),np.ones((1,9)))
S=np.kron(np.eye(3),np.ones((1,15)))

# Minimum metric-error projection subject to exact per-colour kernel sums.
U=np.linalg.solve(A,L.T)
F=U@np.linalg.inv(L@U)
P=np.linalg.solve(A,B)
T=P+F@(S-L@P)
projected=source@T.T

# The minimum-norm DC component is metric-orthogonal to the zero-sum component.
dc=(source@S.T)@F.T
detail=projected-dc
energy=lambda X,M: np.einsum("oi,ij,oj->o",X,M,X)
source_energy=energy(source,K)
dc_energy=energy(dc,A)
detail_energy=energy(detail,A)
assert np.all(source_energy>dc_energy)
assert np.all(detail_energy>0)
gain=np.sqrt((source_energy-dc_energy)/detail_energy)
target=dc+gain[:,None]*detail

weights=np.ascontiguousarray(target.reshape(32,3,3,3),dtype=np.float64)
bias=np.array(D["conv1_b"],dtype=np.float64,copy=True)
assert np.isfinite(weights).all() and np.isfinite(bias).all()
assert max(np.max(np.abs(weights)),np.max(np.abs(bias)))<=1e6
np.savez("/work/answer.npz",conv1_w=weights,conv1_b=bias)

def embedded(V):
    out=np.zeros((32,45))
    out[:,keep]=V
    return out

crop=D["conv1_w"][:,:,:,1:4].copy()
fold=crop.copy()
fold[:,:,:,0]+=D["conv1_w"][:,:,:,0]
fold[:,:,:,2]+=D["conv1_w"][:,:,:,4]
importance=np.sum(D["conv2_w"]**2,axis=(0,2,3))

print("Final construction: constrained spectral projection plus per-filter norm restoration.")
print("Gain range:",float(gain.min()),float(gain.max()))
print("Largest absolute submitted weight:",float(np.max(np.abs(weights))))
print("Maximum RGB-sum error:",float(np.max(np.abs(target@L.T-source@S.T))))
print("Maximum relative metric-norm error:",
      float(np.max(np.abs(energy(target,A)/source_energy-1))))
print("Bias unchanged:",np.array_equal(bias,D["conv1_b"]))
print("\nWeight-only diagnostics [mean relative squared error, conv2-norm-weighted error, mean norm ratio]:")
for name,V in [("crop",crop.reshape(32,27)),
               ("fold",fold.reshape(32,27)),
               ("projection",projected),("answer",target)]:
    E=embedded(V)
    error=energy(source-E,K)
    print(name,
          float(np.mean(error/source_energy)),
          float(np.sum(importance*error)/np.sum(importance*source_energy)),
          float(np.mean(np.sqrt(energy(E,K)/source_energy))))
print("Saved /work/answer.npz; no network evaluations were performed.")
