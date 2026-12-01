# WHY: Build camera-blur and kernel Gram matrices, including reflection borders.
# These are operator/weight calculations, not network evaluations or fitted examples.
import numpy as np
D = np.load('/work/source_arrays.npz')
N = 64
blur = D['cam_blur']
B = np.zeros((N,N))
def reflect(j):
    j = j % (2*(N-1))
    return j if j < N else 2*(N-1)-j
for p in range(N):
    for d,k in zip(range(-5,6),blur):
        B[p,reflect(p+d)] += k
pos = np.arange(0,N,2)
def selectors(offsets):
    out = []
    for d in offsets:
        P = np.zeros((len(pos),N))
        q=pos+d
        valid=(q>=0)&(q<N)
        P[np.arange(len(pos))[valid],q[valid]]=1
        out.append(P)
    return np.array(out)
Y=selectors(np.arange(-1,2))
X=selectors(np.arange(-2,3))
ls = 2.0**np.arange(-1,5.01,0.5)
dist=np.arange(N)[:,None]-np.arange(N)[None,:]
G=np.zeros((15,15)); H=G.copy(); Q=G.copy()
for ell in ls:
    C=np.exp(-0.5*(dist/ell)**2)
    def inner(P, U, V):
        return np.einsum('aoi,ij,boj->ab',P@U,C,P@V)/len(pos)
    gy=inner(Y,B,B); gx=inner(X,B,B)
    hy=inner(Y,B,np.eye(N)); hx=inner(X,B,np.eye(N))
    qy=inner(Y,np.eye(N),np.eye(N)); qx=inner(X,np.eye(N),np.eye(N))
    G+=np.kron(gy,gx)/len(ls)
    H+=np.kron(hy,hx)/len(ls)
    Q+=np.kron(qy,qx)/len(ls)
w=D['conv1_w'].reshape(-1,15)
print("G eigenvalues:",np.linalg.eigvalsh(G))
print("Q eigenvalues:",np.linalg.eigvalsh(Q))
base_energy=np.einsum('ai,ij,aj->',w,Q,w)
def stats(T):
    v=w@T.T
    e=np.einsum('ai,ij,aj->',v,G,v)
    cross=np.einsum('ai,ij,aj->',v,H,w)
    return (np.linalg.norm(v)/np.linalg.norm(w),
            np.sqrt(max(0,e+base_energy-2*cross)/base_energy),
            np.sqrt(e/base_energy),
            np.linalg.norm(v.sum(1)-w.sum(1))/np.linalg.norm(w.sum(1)))
print("gain, relative operator error, effective norm ratio, DC error")
print("unmodified", stats(np.eye(15)))
one=np.ones(15)
for ridge in [0, 1e-5, 1e-4, 1e-3, 3e-3, 1e-2]:
    L=G+ridge*np.eye(15)
    T=np.linalg.solve(L,H+ridge*np.eye(15))
    print("ridge",ridge,stats(T))
    # Exact preservation of kernel sums.
    z=np.linalg.solve(L,one)
    Tc=T+np.outer(z,(one-one@T))/(one@z)
    print("  DC-constrained",stats(Tc))
np.savez('/work/blur_operator_analysis.npz',B=B,G=G,H=H,Q=Q,scales=ls)
