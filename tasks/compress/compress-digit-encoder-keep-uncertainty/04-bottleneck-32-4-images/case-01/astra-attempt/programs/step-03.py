# WHY: Construct predetermined rank-32 candidates using weight-only metrics
# and supplied input summary statistics; prepare diagnostic inputs only.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
import json
z = np.load("/work/source_arrays.npz")
mom = np.load("/work/moments.npz")
A, M, L = z["W"], z["M"], z["L"]
D1, D2, e1 = z["D1"], z["D2"], z["e1"]
mc, Cc, Ec = mom["cal_mean"], mom["cal_cov"], mom["cal_second"]
md, Cd, Ed = mom["decoder_mean"], mom["decoder_cov"], mom["decoder_second"]

# Input metrics: decoder/calibration moments with residual uncertainty.
support = np.sum(D2**2,axis=1)
support /= np.median(support)
Cbase = .5*Ec + .5*Ed + .025*np.diag(np.maximum(support,.02))
m = .8*mc + .2*np.clip(md,0,1)
v = .65*m*(1-m) + .0003
sd = np.sqrt(np.maximum(np.diag(Cd),1e-12))
corr = Cd / np.outer(sd,sd)
yy,xx = np.mgrid[:8,:8]
coords = np.column_stack([yy.ravel(),xx.ravel()])
dist2 = np.sum((coords[:,None]-coords[None,:])**2,axis=2)
spatial = np.exp(-dist2/(2*.85**2))
Crob = np.outer(m,m) + .55*corr*np.sqrt(np.outer(v,v))
Crob += .25*spatial*np.sqrt(np.outer(v,v)) + .20*Cc + .08*np.diag(v)

H = M.T@M + L.T@L
Gheads = H + np.diag(np.diag(H))
def angular_metric(H,C):
    K = A@C@A.T
    s = np.sqrt(np.maximum(np.diag(K),1e-20))
    R = np.clip(K/np.outer(s,s),-1,1)
    gate = .25 + np.arcsin(R)/(2*np.pi)
    return H*gate + .01*np.diag(np.diag(H))
Gangle = angular_metric(H,Crob)

# Expected decoder Jacobian Gram from Gaussian half-space probabilities.
S = D1@D1.T
sd1 = np.sqrt(np.diag(S))
aa = e1/sd1
rho = np.clip(S/np.outer(sd1,sd1),-1,1)
nodes, qw = leggauss(96)
t = rho[...,None]*(nodes+1)/2
den = np.maximum(1-t*t,1e-15)
a1,a2 = aa[:,None,None],aa[None,:,None]
integrand = np.exp(-(a1*a1-2*t*a1*a2+a2*a2)/(2*den))/(2*np.pi*np.sqrt(den))
P = ndtr(aa)[:,None]*ndtr(aa)[None,:] + rho/2*np.sum(integrand*qw,axis=-1)
np.fill_diagonal(P,ndtr(aa))
J = D1.T@((D2.T@D2)*P)@D1
Qlatent = np.eye(8) + J/(np.trace(J)/8)
Hrecon = M.T@Qlatent@M + L.T@L
Grecon = angular_metric(Hrecon,Crob)

def roots(B):
    ev,Q = np.linalg.eigh((B+B.T)/2)
    ev = np.maximum(ev,max(ev[-1]*1e-12,1e-14))
    return (Q*np.sqrt(ev))@Q.T, (Q/np.sqrt(ev))@Q.T

def compress(name,G,C,preserve=None):
    G = G/(np.trace(G)/128)
    C = C/(np.trace(C)/64)
    Gh,Gi = roots(G)
    Ch,Ci = roots(C)
    T = Gh@A@Ch
    if preserve is None:
        left,s,right = np.linalg.svd(T,full_matrices=False)
        U = Gi@(left[:,:32]*np.sqrt(s[:32]))
        V = (np.sqrt(s[:32])[:,None]*right[:32])@Ci
    else:
        u = Gh@A@preserve
        u /= np.linalg.norm(u)
        Trest = T-np.outer(u,u@T)
        left,s,right = np.linalg.svd(Trest,full_matrices=False)
        U = Gi@np.column_stack([u,left[:,:31]*np.sqrt(s[:31])])
        V = np.vstack([u@T,np.sqrt(s[:31])[:,None]*right[:31]])@Ci
    U,V = np.asarray(U,dtype=np.float64),np.asarray(V,dtype=np.float64)
    np.savez("/work/"+name+".npz",U=U,V=V)
    E = A-U@V
    score = np.trace(Gangle@E@Crob@E.T)
    print(name, "weight-metric residual",score,
          "Frobenius residual",np.linalg.norm(E),
          "factor max",max(np.abs(U).max(),np.abs(V).max()))
    if preserve is not None:
        print("  summary-mean linear preservation residual",np.linalg.norm(E@preserve))
    return "/work/"+name+".npz"

files = [
    compress("plain",np.eye(128),np.eye(64)),
    compress("moment_input",np.eye(128),Cbase),
    compress("moment_heads",Gheads,Cbase),
    compress("spatial_angular",Gangle,Crob),
    compress("spatial_decoder",Grecon,Crob),
    compress("spatial_meanexact",Gangle,Crob,preserve=mc),
]
np.savez("/work/design_metrics.npz",Cbase=Cbase,Crob=Crob,
         Gangle=Gangle,Grecon=Grecon,mean=m,variance=v,J=J)
with open("/work/candidates.json","w") as f:
    json.dump(files,f,indent=2)

# These inputs are merely written for later EXECUTE calls.
X = z["X_cal"]
np.save("/work/cal.npy",X)
probes = list(X.copy())
for dy,dx,amount in [(-1,0,.5),(1,0,.5),(0,-1,.25),(0,1,.25)]:
    for image in X.reshape(-1,8,8):
        shifted = np.zeros((8,8))
        ys=slice(max(0,dy),min(8,8+dy))
        xs=slice(max(0,dx),min(8,8+dx))
        shifted[ys,xs]=image[slice(max(0,-dy),min(8,8-dy)),
                             slice(max(0,-dx),min(8,8-dx))]
        probes.append(np.round(np.clip((1-amount)*image+amount*shifted,0,1)*16).ravel()/16)
for scale in [.8,1.1]:
    probes.extend(np.round(np.clip(scale*X,0,1)*16)/16)
probes.extend(np.round((.7*X+.3*np.roll(X,1,axis=0))*16)/16)
probes = np.asarray(probes)
np.save("/work/structured_probes.npy",probes)
for i in range(2):
    np.save(f"/work/probes_{i}.npy",probes[16*i:16*(i+1)])
# A fixed broader stress set derived only from the summary covariance.
rng=np.random.default_rng(17031)
Ccenter = Crob-np.outer(m,m)
ev,Q=np.linalg.eigh(Ccenter)
gauss=m+rng.standard_normal((16,64))@((Q*np.sqrt(np.maximum(ev,0))).T)
gauss=np.round(np.clip(gauss,0,1)*16)/16
np.save("/work/probes_2.npy",gauss)
print("candidate files:",files)
print("diagnostic batch shapes:",probes[:16].shape,probes[16:].shape,gauss.shape)
