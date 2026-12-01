# WHY: Refine a covariance-weighted kernel metric from folded weights alone,
# then measure projection loss and the gains needed to retain filter norms.
import numpy as np
from scipy.optimize import minimize_scalar

z = np.load("/work/source_weights.npz")
a = np.load("/work/metric_analysis.npz")
w = z["conv1_w"].reshape(32,3,15)
wc, U, Ks, scales = a["wc"], a["U"], a["Ks"], a["scales"]
sel = np.array([6,7,8])
pairs = [(0,0),(1,1),(2,2),(0,1),(0,2),(1,2)]

def metric(beta):
    weights = scales**(beta-2)
    weights /= weights.sum()
    K = np.einsum("s,sij->ij",weights,Ks)
    E = np.einsum("oci,ij,odj->ocd",wc,K,wc)
    A = np.column_stack([E[:,i,j]*(1 if i==j else 2) for i,j in pairs])
    vals = np.linalg.lstsq(A,np.ones(32),rcond=None)[0]
    C = np.zeros((3,3))
    for val,(i,j) in zip(vals,pairs):
        C[i,j] = C[j,i] = val
    eig = np.linalg.eigvalsh(C)
    score = np.mean((A@vals-1)**2)
    if eig.min() <= 0:
        score += 100*(-eig.min()+1e-6)
    return score,K,C,A@vals

for beta in np.arange(2.2,3.11,.1):
    score,K,C,e = metric(beta)
    print("beta",round(beta,2),"RMS energy deviation",round(np.sqrt(score),4),
          "cov eigenvalues",np.round(np.linalg.eigvalsh(C),4))
opt = minimize_scalar(lambda t: metric(t)[0],bounds=(2.3,3.1),method="bounded")
beta = float(opt.x)
score,K,C,e = metric(beta)
print("Chosen metric exponent:",beta)
print("Color covariance in L/RG/BY basis:\n",C)
print("RGB covariance:\n",U.T@C@U)
print("Source metric energies:\n",np.round(e,3))

Ktt = K[np.ix_(sel,sel)]
Kts = K[sel]
P0 = np.linalg.solve(Ktt,Kts)
q = np.linalg.solve(Ktt,np.ones(3))
q /= q.sum()
P = P0 + np.outer(q,np.ones(15)-P0.sum(axis=0))
small = np.einsum("ij,ocj->oci",P,wc)
anchor = wc.sum(-1)[:,:,None]*q[None,None,:]
detail = small-anchor
def energy(k,S):
    return np.einsum("oci,cd,ij,odj->o",k,C,S,k)
es = energy(wc,K)
et = energy(small,Ktt)
ea = energy(anchor,Ktt)
ed = energy(detail,Ktt)
gain = np.sqrt(np.maximum(es-ea,0)/np.maximum(ed,1e-12))
cross = np.einsum("oci,cd,ij,odj->o",small,C,Kts,wc)
print("Projection map:\n",np.round(P,4))
print("Per filter: source energy, projected energy, DC-anchor energy, correlation, detail gain")
for o in range(32):
    print(o,*np.round([es[o],et[o],ea[o],cross[o]/np.sqrt(es[o]*et[o]),gain[o]],4))
# Bias/DC relationship is another weight-only diagnostic, not an image run.
DC = wc.sum(-1)
coef = np.linalg.lstsq(np.column_stack([DC,np.ones(32)]),z["conv1_b"],rcond=None)[0]
print("Bias/DC least-squares coefficients:",coef)
print("Bias residual RMS:",np.sqrt(np.mean((z["conv1_b"]-np.column_stack([DC,np.ones(32)])@coef)**2)))
np.savez("/work/conversion_metric.npz", beta=beta,K=K,C=C,U=U,P=P,q=q,
         small=small,anchor=anchor,detail=detail,
         source_energy=es,projected_energy=et,anchor_energy=ea,
         detail_gain=gain,source_correlation=cross/np.sqrt(es*et))
