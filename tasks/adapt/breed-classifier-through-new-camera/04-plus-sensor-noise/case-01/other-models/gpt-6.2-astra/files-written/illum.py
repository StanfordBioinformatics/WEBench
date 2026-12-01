
import numpy as np
from scipy.optimize import nnls
from tone import aligns
from prior import ry,rx
def illum(W,o,info,bl,m):
    cal=info['cal']
    v=o['conv1_w'].reshape(32,3,15)
    dc2=W['conv2_w'].sum((2,3))
    w=W['conv1_w'].reshape(32,45)
    norm=((w@m['SS']*w).sum(1))**.5
    h=v-v.mean(2,keepdims=True)
    sl=.65*cal[:,:,2]+.35*cal[:,:,3]
    A=W['cam_gain'][0]*W['cam_mix']
    DL=np.mean(np.linalg.solve(A,cal[2,:,0]-cal[1,:,0]))
    norms=[]
    for slope in sl:
        hk=(h*slope[None,:,None]).reshape(32,45)
        norms.append(np.maximum(0,(hk@m['ZZ0']*hk).sum(1))**.5)
    # Linearization of the detail-magnitude modulation, shrunk since texture is not spatially uniform.
    k=.70*.33*(norms[1]-norms[2])/DL*(norms[0]/norm).clip(0,1)
    # Synthesize a low-pass luminance direction using the two signs of the DC filter bank.
    read=np.zeros(32)
    rho=aligns(W,bl)
    for r,sgn in [(1,-1),(2,1)]:
        sel=np.where(sgn*rho>.63)[0]
        # Reconstruct the low-pass weight in each half using the appropriate camera Jacobian.
        z=(v[sel]*sl[r][None,:,None]).reshape(-1,45)
        G=z@m['ZZ0']@z.T
        G+=np.diag(.22*norm[sel]**2/(abs(rho[sel])**4))
        rhs=z@m['ZS']@(np.ones(45)/45)
        C=np.linalg.cholesky(G)
        a=nnls(C.T,np.linalg.solve(C,sgn*rhs))[0]
        read[sel]=sgn*a
    corr=(dc2@k)[:,None]*read
    return corr,k,read
def center(W,mu,m):
    w=W['conv1_w'].reshape(32,3,15)
    norm2=np.einsum('ip,pq,iq->i',w.reshape(32,45),m['SS'],w.reshape(32,45))
    prob=lambda r,n: np.mean((2*np.arange(n//2)[:,None]+r>=0)&(2*np.arange(n//2)[:,None]+r<n),axis=0)
    p1=prob(ry,64)*prob(rx,64)
    beta=W['conv1_b']+np.einsum('icp,p,c->i',w,p1,mu)
    p2=prob(np.arange(-2,3),32)[:,None]*prob(np.arange(-1,2),32)
    D=np.einsum('oiyx,yx->oi',W['conv2_w'],p2)
    flat=w.sum(2)
    # Regularized negative-bias projection to retain the center encoded by folded conv2 BN.
    ref=.37*np.sqrt(norm2)+.50*beta
    return np.linalg.solve(D.T@D+1.6*np.eye(32),1.6*ref-D.T@W['conv2_b']),p2
