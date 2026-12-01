# WHY: Compare kernel quadratic forms under explicit smooth-image priors, and inspect folded-bias/DC alignment.
# These are weight calculations only; no images, outputs, or hidden activations are computed.
import numpy as np
from scipy.spatial.distance import cdist
w = np.asarray(W["conv1_w"])
b = np.asarray(W["conv1_b"])
D = w.sum(axis=(2,3))
A = np.column_stack([-D, np.ones(32)])
coef = np.linalg.lstsq(A, b, rcond=None)[0]
print("Bias/DC weight-to-weight alignment: RGB mean parameters and common offset:", coef)
print("Alignment residual RMS:", np.sqrt(np.mean((b-A@coef)**2)))
print("channel, RGB DC sums, common-color fraction of squared kernel norm")
for o in range(32):
    frac = np.sum(w[o].sum(axis=0)**2)/(3*np.sum(w[o]**2))
    print(o, np.round(D[o],3), round(frac,3))

pos = np.array([(y,x) for y in [-1,0,1] for x in range(-2,3)])
center = np.arange(5,10)
f = (np.arange(512)-256)*(2*np.pi/512)
fy,fx = np.meshgrid(f,f,indexing="ij")
color = 0.9*np.ones((3,3))+0.1*np.eye(3)
for alpha,blur in [(2.0,0.0),(2.2,0.35),(2.4,0.5)]:
    spectrum = (fx*fx+fy*fy+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*(fx*fx+fy*fy))
    def cov(dy,dx):
        return np.sum(spectrum*np.cos(dy*fy+dx*fx))/np.sum(spectrum)
    C = np.array([[cov(*(p-q)) for q in pos] for p in pos])
    P = np.linalg.solve(C[np.ix_(center,center)], C[center,:]).T
    wp = np.einsum("ocp,pq->ocq",w.reshape(32,3,15),P)
    ws = w.sum(axis=2)
    var = np.einsum("ocp,cd,pq,odq->o",w.reshape(32,3,15),color,C,w.reshape(32,3,15))
    varp = np.einsum("ocp,cd,pq,odq->o",wp,color,C[np.ix_(center,center)],wp)
    vars = np.einsum("ocp,cd,pq,odq->o",ws,color,C[np.ix_(center,center)],ws)
    print("\nPrior alpha, blur:",alpha,blur,"C(1), C(2):",cov(1,0),cov(2,0))
    print("Off-row projection:\n",np.round(P[:5],3))
    print("Source kernel RMS:",np.round(np.sqrt(var),3))
    print("Projected/source RMS:",np.round(np.sqrt(varp/var),3))
    print("Row-sum/source RMS:",np.round(np.sqrt(vars/var),3))
