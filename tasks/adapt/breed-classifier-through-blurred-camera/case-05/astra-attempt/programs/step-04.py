# WHY: Construct weight-space projection matrices for compensating blur within conv1's fixed support.
# The multiscale matrices define a coefficient-space norm, not generated images or network activations.
import numpy as np
from scipy.ndimage import convolve1d
z = np.load("/work/source_arrays.npz")
b = z["cam_blur"]
N = 64
C = convolve1d(np.eye(N), b, axis=0, mode="mirror")
positions = np.arange(0,N,2)
def shifts(offsets):
    A = np.zeros((len(offsets),len(positions),N))
    for t,d in enumerate(offsets):
        j=positions+d
        ok=(j>=0)&(j<N)
        A[t,np.where(ok)[0],j[ok]]=1
    return A
Ah, Aw = shifts(np.arange(-1,2)), shifts(np.arange(-2,3))
Bh, Bw = Ah@C, Aw@C
d = np.arange(N)[:,None]-np.arange(N)[None,:]
scales = [0.5,1.,2.,4.,8.,16.,32.]
G=np.zeros((15,15)); H=G.copy(); O=G.copy()
Gi=G.copy(); Hi=G.copy(); Oi=G.copy()
interior = np.zeros(32); interior[3:-3]=1
for ell in scales:
    R=np.exp(-0.5*(d/ell)**2)
    def gram(A,B,mask=None):
        if mask is None: mask=np.ones(32)
        return np.einsum("aoi,ij,boj,o->ab",A,R,B,mask,optimize=True)/mask.sum()
    G+=np.kron(gram(Bh,Bh),gram(Bw,Bw))
    H+=np.kron(gram(Bh,Ah),gram(Bw,Aw))
    O+=np.kron(gram(Ah,Ah),gram(Aw,Aw))
    Gi+=np.kron(gram(Bh,Bh,interior),gram(Bw,Bw,interior))
    Hi+=np.kron(gram(Bh,Ah,interior),gram(Bw,Aw,interior))
    Oi+=np.kron(gram(Ah,Ah,interior),gram(Aw,Aw,interior))
w=z["conv1_w"].reshape(-1,15).T
def report(label,g,h,o):
    T=np.linalg.solve(g,h)
    wp=T@w
    energy=np.sum(w*(o@w))
    e0=np.sum(w*((g-2*h+o)@w))/energy
    e1=(np.sum(wp*(g@wp))-2*np.sum(wp*(h@w))+energy)/energy
    print(label,"condition",np.linalg.cond(g),"original error",e0,
          "projected error",e1,"weight norm ratio",np.linalg.norm(wp)/np.linalg.norm(w),
          "DC change rms",np.sqrt(np.mean((wp.sum(axis=0)-w.sum(axis=0))**2)))
    print("map:",np.round(T,3))
    return T
T=report("including boundary",G,H,O)
Ti=report("interior",Gi,Hi,Oi)
np.savez("/work/projection_metrics.npz",G=G,H=H,O=O,Gi=Gi,Hi=Hi,Oi=Oi,T=T,Ti=Ti)
