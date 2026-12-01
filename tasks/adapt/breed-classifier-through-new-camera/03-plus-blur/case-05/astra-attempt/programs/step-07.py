# WHY: Build covariance-weighted convolution-operator metrics, including exact reflection/padding geometry and analytic camera-response curvature moments.
import numpy as np
from scipy.special import hyp2f1
S = np.load("/work/source_arrays.npz")
T = np.load("/work/affine_camera.npz")
h = S["cam_blur"]
Q,ell,alpha = T["Q"],float(T["ell"]),float(T["alpha"])
M = S["cam_gain"][0]*S["cam_mix"]
g = S["cam_gamma"]
lo = .5-.5*M.sum(1)
width = M.sum(1)
aa,bb = T["beta_a"],T["beta_b"]
def umoment(power):
    return lo**power*hyp2f1(-power,aa,aa+bb,-width/lo)
mean_y, var_y = T["mean_y"],T["var_y"]
cov_uy = .5*2**g*umoment(g+1)-T["mu_u"]*mean_y
var_u = np.diag(T["cov_u"])
response_slope = cov_uy/var_u
response_residual_var = np.maximum(0,var_y-cov_uy**2/var_u)
Qmix = M@Q@M.T
corr_mix = Qmix/np.sqrt(np.outer(np.diag(Qmix),np.diag(Qmix)))
E = 16*np.sqrt(np.outer(response_residual_var,response_residual_var))*corr_mix**2
print("Response linear correlations:",cov_uy/np.sqrt(var_u*var_y))
print("Residual response covariance (standardised camera units):\n",E)

def axis_designs(offsets):
    out = {}
    for center in range(0,64,2):
        loc = center+offsets
        valid = (loc>=0)&(loc<64)
        records = []
        touched = set()
        for j,p in enumerate(loc):
            if not valid[j]:
                continue
            touched.add(int(p))
            for delta,w in zip(range(-5,6),h):
                q = int(p+delta)
                if q<0: q=-q
                if q>=64: q=126-q
                touched.add(q)
                records.append((q,j,w))
        coords = np.array(sorted(touched))
        index = {int(p):i for i,p in enumerate(coords)}
        B = np.zeros((len(coords),len(offsets)))
        P = np.zeros_like(B)
        for p,j,w in records:
            B[index[p],j] += w
        for j,p in enumerate(loc):
            if valid[j]: P[index[int(p)],j]=1
        rel = coords-coords[0]
        key = (rel.tobytes(),B.tobytes(),P.tobytes())
        if key in out:
            out[key][-1] += 1
        else:
            out[key] = [rel,B,P,1]
    return list(out.values())

rows = axis_designs(np.arange(-1,2))
cols = axis_designs(np.arange(-2,3))
N = np.zeros((15,15))
R = np.zeros_like(N)
U = np.zeros_like(N)
Nr = np.zeros_like(N)
mbar = np.zeros(15)
mm = np.zeros_like(N)
blur0 = float(T["blur_factor"])
for yr,By,Py,ny in rows:
    for xr,Bx,Px,nx in cols:
        B = np.kron(By,Bx)
        P = np.kron(Py,Px)
        yy,xx = np.meshgrid(yr,xr,indexing="ij")
        coords = np.column_stack((yy.ravel(),xx.ravel()))
        dist = np.linalg.norm(coords[:,None]-coords[None,:],axis=-1)
        C = np.exp(-(dist/ell)**alpha)
        np_ = B.T@C@B
        rp_ = B.T@C@P
        up_ = P.T@C@P
        mask = P.sum(0)
        prob = ny*nx/1024.
        N += prob*np_
        R += prob*rp_
        U += prob*up_
        Nr += prob*(np_/blur0)**2
        mbar += prob*mask
        mm += prob*np.outer(mask,mask)
Smask = mm-np.outer(mbar,mbar)
mu = T["mu"]
mu_cam = 4*(mean_y-.5)
J = np.diag(response_slope)@M
Nfull = np.kron(J@Q@J.T,N)+np.kron(E,Nr)+np.kron(np.outer(mu_cam,mu_cam),Smask)
Rfull = np.kron(J@Q,R)+np.kron(np.outer(mu_cam,mu),Smask)
Ufull = np.kron(Q,U)+np.kron(np.outer(mu,mu),Smask)
print("Distinct axis geometries:",len(rows),len(cols))
print("Camera metric eigenvalue range:",np.linalg.eigvalsh(Nfull)[[0,-1]])
print("Mean valid-tap mask:\n",mbar.reshape(3,5))
np.savez("/work/operator_metrics.npz",
         N=Nfull,R=Rfull,U=Ufull,mbar=mbar,mu=mu,mu_cam=mu_cam,
         spatial_N=N,spatial_R=R,spatial_U=U,spatial_Nres=Nr,
         Smask=Smask,J=J,E=E,response_slope=response_slope)
