# WHY: Refine the camera-equation covariance expansion, finalize the same weight-space projection, and algebraically verify its linear-camera limiting case.
import numpy as np
from scipy.special import roots_jacobi, eval_jacobi
S = np.load("/work/source_arrays.npz")
T = np.load("/work/affine_camera.npz")
G = np.load("/work/operator_metrics.npz")
M = S["cam_gain"][0]*S["cam_mix"]
g = S["cam_gamma"]
Q,ell,alpha = T["Q"],float(T["ell"]),float(T["alpha"])
lo = .5-.5*M.sum(1)
width = M.sum(1)
degree = 8
coeff = np.zeros((3,degree+1))
for c in range(3):
    aa,bb = float(T["beta_a"][c]),float(T["beta_b"][c])
    nodes,weights = roots_jacobi(96,bb-1,aa-1)
    weights /= weights.sum()
    u = lo[c]+width[c]*(nodes+1)/2
    response = .5*(2*u)**g[c]
    for k in range(degree+1):
        poly = eval_jacobi(k,bb-1,aa-1,nodes)
        poly /= np.sqrt(weights@(poly*poly))
        coeff[c,k] = weights@(response*poly)
print("Response variance beyond degree 8:",T["var_y"]-np.sum(coeff[:,1:]**2,axis=1))
print("Higher-order fraction of nonlinear residual:",
      np.sum(coeff[:,3:]**2,axis=1)/np.sum(coeff[:,2:]**2,axis=1))

h = S["cam_blur"]
def axis_designs(offsets):
    out = {}
    for center in range(0,64,2):
        loc = center+offsets
        valid = (loc>=0)&(loc<64)
        records, touched = [],set()
        for j,p in enumerate(loc):
            if not valid[j]: continue
            touched.add(int(p))
            for delta,w in zip(range(-5,6),h):
                q = int(p+delta)
                if q<0: q=-q
                if q>=64: q=126-q
                touched.add(q)
                records.append((q,j,w))
        coords = np.array(sorted(touched))
        ix = {int(p):i for i,p in enumerate(coords)}
        B = np.zeros((len(coords),len(offsets)))
        P = np.zeros_like(B)
        for p,j,w in records: B[ix[p],j] += w
        for j,p in enumerate(loc):
            if valid[j]: P[ix[int(p)],j]=1
        rel = coords-coords[0]
        key=(rel.tobytes(),B.tobytes(),P.tobytes())
        if key in out: out[key][-1]+=1
        else: out[key]=[rel,B,P,1]
    return list(out.values())
powers = np.zeros((degree-1,15,15))
for yr,By,Py,ny in axis_designs(np.arange(-1,2)):
    for xr,Bx,Px,nx in axis_designs(np.arange(-2,3)):
        B = np.kron(By,Bx)
        yy,xx = np.meshgrid(yr,xr,indexing="ij")
        xy = np.column_stack((yy.ravel(),xx.ravel()))
        dist = np.linalg.norm(xy[:,None]-xy[None,:],axis=-1)
        cov = np.exp(-(dist/ell)**alpha)
        nc = (B.T@cov@B)/float(T["blur_factor"])
        prob = ny*nx/1024.
        for k in range(2,degree+1):
            powers[k-2] += prob*nc**k

Qmix = M@Q@M.T
corr_mix = Qmix/np.sqrt(np.outer(np.diag(Qmix),np.diag(Qmix)))
N = np.kron(G["J"]@Q@G["J"].T,G["spatial_N"])
N += np.kron(np.outer(G["mu_cam"],G["mu_cam"]),G["Smask"])
for k in range(2,degree+1):
    Ek = 16*np.outer(coeff[:,k],coeff[:,k])*corr_mix**k
    N += np.kron(Ek,powers[k-2])
N = (N+N.T)/2
R,U = G["R"],G["U"]
K = S["conv1_w"].reshape(32,45)
P = np.kron(np.eye(3),np.ones((1,15)))
D = S["conv1_w"].sum((2,3))

def project(N,R,U,dc):
    H = np.linalg.solve(N,P.T)
    B = P@H
    Ldc = H@np.linalg.solve(B,dc.T)
    Lls = np.linalg.solve(N,R@K.T)
    V = Lls-H@np.linalg.solve(B,P@Lls)
    target = np.einsum("oi,ij,oj->o",K,U,K)
    minimum = np.einsum("io,ij,jo->o",Ldc,N,Ldc)
    free = np.einsum("io,ij,jo->o",V,N,V)
    assert np.all(target>minimum) and np.all(free>0)
    scale = np.sqrt((target-minimum)/free)
    return (Ldc+V*scale).T,target

L,target = project(N,R,U,D@T["A"])
bias = S["conv1_b"]+K@np.kron(G["mu"],G["mbar"])-L@np.kron(G["mu_cam"],G["mbar"])
v = np.einsum("oi,ij,oj->o",L,N,L)
corr = np.einsum("oi,ij,oj->o",L,R,K)/np.sqrt(v*target)

# Linear, unblurred camera: the result must be the exact channel inverse.
mu = G["mu"]
mu_linear = M@mu
Usp,Smask = G["spatial_U"],G["Smask"]
N0 = np.kron(M@Q@M.T,Usp)+np.kron(np.outer(mu_linear,mu_linear),Smask)
R0 = np.kron(M@Q,Usp)+np.kron(np.outer(mu_linear,mu),Smask)
L0,_ = project(N0,R0,U,D@np.linalg.inv(M))
expected = np.einsum("ocij,cd->odij",S["conv1_w"],np.linalg.inv(M)).reshape(32,45)
unit_error = np.max(np.abs(L0-expected))
assert unit_error<1e-8
print("Linear-camera algebraic unit-check max error:",unit_error)
print("Final DC constraint max error:",np.max(np.abs(L@P.T-D@T["A"])))
print("Final metric variance relative error:",np.max(np.abs(v/target-1)))
print("Final metric correlations min/mean:",corr.min(),corr.mean())
print("Final coefficient max magnitude:",np.max(np.abs(L)))

names = [k for k in S.files if not k.startswith("cam_")]
answer = {k:np.array(S[k],dtype=np.float64) for k in names}
answer["conv1_w"] = np.asarray(L.reshape(32,3,3,5),dtype=np.float64)
answer["conv1_b"] = np.asarray(bias,dtype=np.float64)
assert len(answer)==17
assert all(np.isfinite(a).all() and np.max(np.abs(a))<=1e6 for a in answer.values())
np.savez("/work/answer.npz",**answer)
np.savez("/work/final_weight_diagnostics.npz",correlation=corr,response_coefficients=coeff,
         metric=N,linear_unit_error=unit_error)
print("Written /work/answer.npz; only conv1_w and conv1_b changed.")
