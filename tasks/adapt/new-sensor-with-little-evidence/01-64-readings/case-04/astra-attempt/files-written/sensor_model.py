
import numpy as np
s = np.load("/work/statistics.npz")
order = s["planes"].astype(int).ravel()
C = s["C"][np.ix_(order,order)]
S = s["S"][np.ix_(order,order)]
mu = s["mu"][order]
m = s["m"][order]
n = int(s["n"])
J = np.linalg.inv(C)
lo = np.r_[np.full(6,-4*np.pi/9),np.full(6,-.4),np.full(12,-1.5)]
hi = -lo
rows = np.arange(0,12,2)

def matrices(q):
    q = np.atleast_2d(q)
    t, l = q[:,:6], q[:,6:12]
    c, ss = np.cos(t)*np.exp(-l), np.sin(t)*np.exp(-l)
    B = np.zeros((len(q),12,12))
    B[:,rows,rows] = c
    B[:,rows,rows+1] = ss
    B[:,rows+1,rows] = -ss
    B[:,rows+1,rows+1] = c
    return B

def value_grad(q):
    q = np.atleast_2d(q)
    B = matrices(q)
    u = m-q[:,12:]
    v = np.einsum("bij,bj->bi",B,u)-mu
    Jv = v@J
    JBS = J@B@S
    val = (2*n*q[:,6:12].sum(axis=1)
           +(n-1)/2*np.sum(B*JBS,axis=(1,2))
           +n/2*np.sum(v*Jv,axis=1))
    G = (n-1)*JBS+n*Jv[:,:,None]*u[:,None,:]
    blocksG = np.stack([G[:,2*b:2*b+2,2*b:2*b+2] for b in range(6)],axis=1)
    blocksB = np.stack([B[:,2*b:2*b+2,2*b:2*b+2] for b in range(6)],axis=1)
    dtheta = np.stack((blocksB[:,:,1,:],-blocksB[:,:,0,:]),axis=2)
    grad = np.empty_like(q)
    grad[:,:6] = np.sum(blocksG*dtheta,axis=(2,3))
    grad[:,6:12] = 2*n-np.sum(blocksG*blocksB,axis=(2,3))
    grad[:,12:] = -n*np.einsum("bij,bi->bj",B,Jv)
    return val, grad

def forward(q):
    q = np.atleast_2d(q)
    t, l = q[:,:6], q[:,6:12]
    c, ss = np.cos(t)*np.exp(l), np.sin(t)*np.exp(l)
    A = np.zeros((len(q),12,12))
    A[:,rows,rows] = c
    A[:,rows,rows+1] = -ss
    A[:,rows+1,rows] = ss
    A[:,rows+1,rows+1] = c
    return A
