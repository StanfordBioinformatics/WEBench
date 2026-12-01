# WHY: Compute analytic Gaussian ReLU moments, then construct the population-optimal
# rank-12 output projection using only weights and recovered distribution moments.
import numpy as np
from scipy.special import ndtr
from scipy.integrate import quad

w = np.load("/work/source_weights.npz")
law = np.load("/work/law.npz")
mu, Sigma = law["mu"], law["Sigma"]
W1, W2 = w["W1"], w["W2"]
scale1 = w["g1"] / np.sqrt(w["v1"])
pre_mean = scale1 * (W1 @ mu + w["b1"] - w["m1"]) + w["be1"]
pre_cov = scale1[:,None] * (W1 @ Sigma @ W1.T) * scale1[None,:]
std = np.sqrt(np.diag(pre_cov))
t = pre_mean/std
rho = np.clip(pre_cov / std[:,None] / std[None,:], -1., 1.)
phi = np.exp(-t*t/2)/np.sqrt(2*np.pi)
Phi = ndtr(t)
hm = std * (phi + t*Phi)
H2 = np.empty((117,117))
np.fill_diagonal(H2, std**2 * ((1+t*t)*Phi + t*phi))
max_quad_error = 0.
for i in range(117):
    for j in range(i):
        r = float(rho[i,j])
        a, b = float(t[i]), float(t[j])
        upper = np.arcsin(r)
        def integrand(theta):
            c = np.cos(theta)
            return np.exp(-0.5*(b*b + ((a-b*np.sin(theta))/c)**2))/(2*np.pi)
        integral, err = quad(integrand, 0., upper, epsabs=2e-14, epsrel=2e-13, limit=200)
        max_quad_error = max(max_quad_error, err)
        P = np.clip(Phi[i]*Phi[j] + integral,
                    max(0., Phi[i]+Phi[j]-1.), min(Phi[i],Phi[j]))
        q = np.sqrt(max(0., 1-r*r))
        if q > 1e-12:
            pa = ndtr((a-r*b)/q)
            pb = ndtr((b-r*a)/q)
            edge = q/(2*np.pi)*np.exp(-0.5*(b*b+((a-r*b)/q)**2))
            moment = (r+a*b)*P + a*phi[j]*pa + b*phi[i]*pb + edge
        elif r > 0:
            lower = max(-a,-b)
            prob = ndtr(-lower)
            dens = np.exp(-lower*lower/2)/np.sqrt(2*np.pi)
            moment = (1+a*b)*prob + (lower+a+b)*dens
        else:
            lo, hi = -a, b
            if lo >= hi:
                moment = 0.
            else:
                plo, phi_hi = ndtr(lo), ndtr(hi)
                flo = np.exp(-lo*lo/2)/np.sqrt(2*np.pi)
                fhi = np.exp(-hi*hi/2)/np.sqrt(2*np.pi)
                moment = (a*b-1)*(phi_hi-plo) + (b-a)*(flo-fhi) - lo*flo + hi*fhi
        H2[i,j] = H2[j,i] = std[i]*std[j]*moment
C = H2 - np.outer(hm,hm)
C = (C+C.T)/2
m2_calc = W2@hm + w["b2"]
z2_cov = W2 @ C @ W2.T
d = w["g2"]/np.sqrt(w["v2"])
S = d[:,None]*z2_cov*d[None,:]
S = (S+S.T)/2
eig, Qall = np.linalg.eigh(S)
r = int(w["rank"][0])
Q = Qall[:,-r:]
U = Q/d[:,None]
V = Q.T@(d[:,None]*W2)
bias = w["b2"] + (W2-U@V)@hm
np.savez("/work/answer.npz", U=U, V=V, b=bias)
np.savez("/work/analytic_moments.npz", hm=hm, C=C, S=S, eig=eig,
         rho=rho, pre_mean=pre_mean, pre_std=std)
print("largest off-diagonal |correlation|:", np.max(np.abs(rho-np.eye(117))))
print("maximum quadrature error estimate:", max_quad_error)
print("hidden covariance smallest eigenvalues:", np.linalg.eigvalsh(C)[:8])
print("m2 consistency absolute/relative:", np.max(np.abs(m2_calc-w["m2"])),
      np.linalg.norm(m2_calc-w["m2"])/np.linalg.norm(w["m2"]))
print("v2 consistency absolute/relative:", np.max(np.abs(np.diag(z2_cov)-w["v2"])),
      np.linalg.norm(np.diag(z2_cov)-w["v2"])/np.linalg.norm(w["v2"]))
print("output total population variance:", np.trace(S))
print("sum g2^2:", np.sum(w["g2"]**2))
print("largest 20 covariance eigenvalues:", eig[::-1][:20])
print("optimal population relative squared error:", eig[:-r].sum()/eig.sum())
print("gate:", w["gate"][0])
print("candidate max absolute entries:", {k: float(np.max(np.abs(a))) for k,a in
      [("U",U),("V",V),("b",bias)]})
