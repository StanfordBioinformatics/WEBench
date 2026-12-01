
import numpy as np
from scipy.optimize import minimize

m = np.load("/work/moments.npz")
C, D, planes = m["C"], m["D"], m["planes"]
mu, nu = m["mu"], m["nu"]
angle_limit = 4*np.pi/9
bounds = [(-angle_limit, angle_limit)]*6 + [(-0.4, 0.4)]*6
J = np.array([[0., -1.], [1., 0.]])
constant = 12*np.log(2) + 0.5*(np.linalg.slogdet(C)[1]+np.linalg.slogdet(D)[1])

def make_A(p):
    A = np.zeros((12,12))
    for b, ids in enumerate(planes):
        t, a = p[b], p[6+b]
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        A[np.ix_(ids, ids)] = np.exp(a)*R
    return A

def objective(p):
    A = make_A(p)
    S = A@C@A.T
    f = np.linalg.slogdet(S+D)[1] - 2*np.sum(p[6:]) - constant
    G = 2*np.linalg.solve(S+D, A@C) - np.linalg.inv(A).T
    grad = np.empty(12)
    for b, ids in enumerate(planes):
        ab = A[np.ix_(ids, ids)]
        gb = G[np.ix_(ids, ids)]
        grad[b] = np.sum(gb*(J@ab))
        grad[6+b] = np.sum(gb*ab)
    return f, grad

def initial():
    p = np.zeros(12)
    for b, ids in enumerate(planes):
        c, d = C[np.ix_(ids,ids)], D[np.ix_(ids,ids)]
        phi_c = 0.5*np.arctan2(2*c[0,1], c[0,0]-c[1,1])
        phi_d = 0.5*np.arctan2(2*d[0,1], d[0,0]-d[1,1])
        p[b] = (phi_d-phi_c+np.pi/2) % np.pi-np.pi/2
        p[6+b] = 0.5*np.log(np.trace(d)/np.trace(c))
    return p
