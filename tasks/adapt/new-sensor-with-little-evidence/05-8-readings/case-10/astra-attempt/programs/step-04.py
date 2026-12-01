# WHY: Infer bounded sensor parameters from supplied mean/covariance statistics only.
# This performs no network evaluation and uses no labels, outputs, or activations.
import numpy as np
from scipy.special import ndtr
from numpy.polynomial.legendre import leggauss
S = np.load("/work/source.npz")
E = np.load("/work/evidence.npz")
C, D, planes = E["C"], E["deploy_x"], E["planes"].astype(int)
n = len(D)
mean = D.mean(0)
scatter = (D-mean).T @ (D-mean)
def gauss_grid(n, lo, hi):
    x, w = leggauss(n)
    return (lo+hi)/2 + (hi-lo)/2*x, (hi-lo)/2*w
theta, wt = gauss_grid(241, -4*np.pi/9, 4*np.pi/9)
lg, wg = gauss_grid(101, -0.4, 0.4)
beta_nodes, wb = gauss_grid(64, -1.5, 1.5)
tt, ll = np.meshgrid(theta, lg, indexing="ij")
t, l = tt.ravel(), ll.ravel()
qw = (wt[:,None]*wg[None,:]).ravel()
cos, sin, g = np.cos(t), np.sin(t), np.exp(l)
A = np.empty((len(t),2,2))
A[:,0,0] = A[:,1,1] = g*cos
A[:,0,1] = -g*sin
A[:,1,0] = g*sin
B = np.swapaxes(A,1,2) / g[:,None,None]**2
phi = lambda x: np.exp(-0.5*x*x)/np.sqrt(2*np.pi)
out = dict(theta=t, loggain=l, A=A, B=B, beta_nodes=beta_nodes, beta_weights=wb,
           mean=mean, scatter=scatter, planes=planes)
np.set_printoptions(precision=5, suppress=True)
for b, ix in enumerate(planes):
    cb = C[np.ix_(ix,ix)]
    sb = scatter[np.ix_(ix,ix)]
    mb = S["mu"][ix]
    Sigma = A @ cb @ np.swapaxes(A,1,2)
    M = A @ mb
    center = mean[ix][None,:] - M
    V = Sigma/n
    sd1 = np.sqrt(V[:,0,0])
    slope = V[:,1,0]/V[:,0,0]
    sd2 = np.sqrt(V[:,1,1]-V[:,0,1]*slope)
    b1 = beta_nodes[None,:]
    c2 = center[:,1,None] + slope[:,None]*(b1-center[:,0,None])
    low = (-1.5-c2)/sd2[:,None]
    high = (1.5-c2)/sd2[:,None]
    Z = ndtr(high)-ndtr(low)
    # Stable upper-tail difference.
    Z = np.where(low>0, ndtr(-low)-ndtr(-high), Z)
    marginal1 = phi((b1-center[:,0,None])/sd1[:,None])/sd1[:,None]
    node_w = marginal1*wb[None,:]
    probability = (node_w*Z).sum(1)
    p_low, p_high = phi(low), phi(high)
    beta2_num = c2*Z + sd2[:,None]*(p_low-p_high)
    beta22_num = ((c2*c2+sd2[:,None]**2)*Z
                  + 2*c2*sd2[:,None]*(p_low-p_high)
                  + sd2[:,None]**2*(low*p_low-high*p_high))
    e_beta = np.stack(((node_w*Z*b1).sum(1), (node_w*beta2_num).sum(1)),axis=1)/probability[:,None]
    e_bb = np.empty((len(t),2,2))
    e_bb[:,0,0] = (node_w*Z*b1*b1).sum(1)/probability
    e_bb[:,0,1] = e_bb[:,1,0] = (node_w*beta2_num*b1).sum(1)/probability
    e_bb[:,1,1] = (node_w*beta22_num).sum(1)/probability
    transformed_scatter = B @ sb @ np.swapaxes(B,1,2)
    energy = np.einsum("ij,nji->n", np.linalg.inv(cb), transformed_scatter)
    logpost = -2*(n-1)*l - 0.5*energy + np.log(probability) + np.log(qw)
    weights = np.exp(logpost-logpost.max())
    weights /= weights.sum()
    avg = lambda x: np.einsum("n,n...->...",weights,x)
    out[f"weights{b}"] = weights
    out[f"beta_mean{b}"] = e_beta
    out[f"beta_second{b}"] = e_bb
    out[f"center{b}"] = center
    out[f"V{b}"] = V
    print("pair",b,ix)
    print("theta degrees mean/sd:",avg(t)*180/np.pi, np.sqrt(avg(t*t)-avg(t)**2)*180/np.pi)
    print("loggain mean/sd:",avg(l), np.sqrt(avg(l*l)-avg(l)**2))
    print("beta mean:",avg(e_beta))
    print("beta sd:",np.sqrt(np.diag(avg(e_bb))-avg(e_beta)**2))
    print("posterior sensor mean:",avg(M+e_beta))
    imax = np.argmax(logpost-np.log(qw))
    print("marginal MAP theta/loggain:",t[imax]*180/np.pi,l[imax])
np.savez_compressed("/work/pair_posterior.npz", **out)
