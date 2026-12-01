# WHY: Decompose parameter-space species and breed contrasts; no activations or examples are used.
import numpy as np
np.set_printoptions(precision=5, suppress=True, linewidth=180)
S = np.load('/work/source_weights.npz')
A, b, F = S['fc2_w'], S['fc2_b'], S['fc1_w']
v = A[:6].mean(0) - A[6:].mean(0)
D = np.concatenate([A[:6]-A[:6].mean(0), A[6:]-A[6:].mean(0)])
U, s, Vt = np.linalg.svd(D, full_matrices=False)
s2 = s*s
proj = Vt @ v
print('within-species squared singular values:', s2)
print('contrast projections squared:', proj*proj)
print('total contrast energy:', v@v)
print('energy orthogonal to within-species contrasts:', v@v-np.sum(proj[:18]**2))
print('group row norms squared means:',
      np.mean(np.sum(A[:6]**2,1)), np.mean(np.sum(A[6:]**2,1)))
print('within-group row norms squared means:',
      np.mean(np.sum(D[:6]**2,1)), np.mean(np.sum(D[6:]**2,1)))
Ac = A-A.mean(0)
q = np.r_[np.full(6,1/6),np.full(14,-1/14)]
G = D @ D.T
print('lambda, norm, cosine with mean contrast, cat/dog parameter projection ranges, combined bias')
for lam in [0.1, 0.25, 0.5, 1., 2., 4., 8.]:
    t = np.linalg.solve(G+lam*np.eye(20), D@v)
    w = v-D.T@t
    # D = P A; apply the same linear combination to the source biases.
    P = np.eye(20)
    P[:6,:6] -= 1/6
    P[6:,6:] -= 1/14
    coeff = q-P@t
    scale = np.linalg.norm(v)/np.linalg.norm(w)
    w *= scale
    coeff *= scale
    p = Ac @ w
    print(lam, np.linalg.norm(w), w@v/(np.linalg.norm(w)*np.linalg.norm(v)),
          (p[:6].min(),p[:6].max()),(p[6:].min(),p[6:].max()),coeff@b)
    print('coefficients:',coeff)
