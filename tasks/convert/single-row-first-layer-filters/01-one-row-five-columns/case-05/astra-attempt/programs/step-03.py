# WHY: Compare kernel-space projections under declared spatial smoothness metrics using weights only.
import numpy as np
from scipy.spatial.distance import cdist

z = np.load("/work/source_weights.npz")
w = z["conv1_w"].reshape(32,3,15)
b = z["conv1_b"]
xy = np.array([(y,x) for y in (-1,0,1) for x in range(-2,3)])
idx = np.arange(5,10)
Q = 0.9*np.ones((3,3)) + 0.1*np.eye(3)
rowsum = w.reshape(32,3,3,5).sum(2)
np.savez("/work/rowsum.npz", conv1_w=rowsum[:,:,None,:], conv1_b=b)

def gram(A,B,R):
    return np.einsum("oci,cd,ij,odj->o",A,Q,R,B)

metrics = {"exponential": np.exp(-cdist(xy,xy)/8.0)}
N = 256
freq = 2*np.pi*np.fft.fftfreq(N)
fy,fx = np.meshgrid(freq,freq,indexing="ij")
for alpha in (2.0, 2.5):
    psd = (fx*fx+fy*fy+(2*np.pi/64)**2)**(-alpha/2)
    psd *= np.exp(-0.35**2*(fx*fx+fy*fy))
    ac = np.fft.ifft2(psd).real
    ac /= ac[0,0]
    delta = xy[:,None,:]-xy[None,:,:]
    metrics["power"+str(alpha)] = ac[delta[:,:,0]%N,delta[:,:,1]%N]

for name,R in metrics.items():
    R0 = R[np.ix_(idx,idx)]
    # Map three kernel rows into one by orthogonal projection in this fixed metric.
    P = np.linalg.solve(R0, R[idx,:]).T
    # Preserve each colour's DC coefficient exactly.
    u = np.linalg.solve(R0, np.ones(5))
    u /= u.sum()
    P += (1-P.sum(1))[:,None]*u[None,:]
    v = w@P
    ve = np.zeros_like(w); ve[:,:,idx]=v
    se = np.zeros_like(w); se[:,:,idx]=rowsum
    a = gram(w,w,R)
    ep = gram(ve,ve,R)
    es = gram(se,se,R)
    cp = gram(w,ve,R)/np.sqrt(a*ep)
    cs = gram(w,se,R)/np.sqrt(a*es)
    print("\nMETRIC",name, "nearest correlations",R[7,8],R[7,9])
    print("Projection of upper row:\n",np.round(P[:5],3))
    print("o | source kernel norm | sum norm ratio, overlap | projected norm ratio, overlap")
    for o in range(32):
        print(o, np.round([np.sqrt(a[o]),np.sqrt(es[o]/a[o]),cs[o],
                           np.sqrt(ep[o]/a[o]),cp[o]],3))
    np.savez("/work/metric_"+name+".npz", R=R, Q=Q, P=P,
             projected=v, source_energy=a, projected_energy=ep,
             rowsum_energy=es, projected_overlap=cp, rowsum_overlap=cs)
