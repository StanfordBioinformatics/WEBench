# WHY: Construct the magnitude-correction rows by matching weight tensors and measure their norms, alignment and overlap with within-pair directions.
import numpy as np
exec(open('/work/geometry.py').read())
open('/work/merge.py','w').write(r'''
def direct(W,R,mg=0.40,gain=2.):
    A=W['fc1_w']
    # Complementary metric treating rectified conv6 axes as the coordinate space.
    c0=1/np.sqrt(2*np.pi)
    Sg=.25*R+(c0**2/2)*R**2+(0.25-1.5*c0**2)*np.eye(len(R))
    e,U=np.linalg.eigh(Sg)
    V=A@(U*np.sqrt(e.clip(0)))
    n=np.linalg.norm(V,axis=1)
    off=mg*A.sum(1)+W['fc1_b']/gain
    r=off/n
    p=ndtr(r); phi=c0*np.exp(-.5*r*r)
    return phi*n+p*off, p[:,None]*V, (phi/(np.sqrt(2)*n))[:,None]*outerrows(V)

def make_merge(W,diagnostic=False):
    B=W['fc2_w']; b=W['fc2_b']; s,t=W['redirect'].astype(int).T
    D=(B[t]-B[s])/2; db=(b[t]-b[s])/2
    M=(B[t]+B[s])/2; mb=(b[t]+b[s])/2
    gain=2.
    # Two views of the same fc1 directions: back to conv6 filters, and in pooled-channel space.
    R=getR(W)
    descs=[(.62,descriptors(W,R,gain=gain)),(.38,direct(W,R,gain=gain))]
    G=np.zeros((128,128)); Y=np.zeros_like(D)
    K=np.zeros_like(G); radial=np.zeros(128)
    slope=np.zeros(len(s))
    for mass,(rad,L,Q) in descs:
        V=D@L
        Kloc=gram(L)+gram(Q)
        dl=np.diag(Kloc)
        # Regularize uncertain or higher-order filter directions.
        reg=np.diag(.09*dl+.035*np.mean(dl))
        G+=mass*(Kloc+reg+np.outer(rad,rad))
        K+=mass*(Kloc+reg)
        radial+=mass*rad
        spread=np.sqrt(np.einsum('ij,ij->i',D@(Kloc+reg),D)+.28**2)
        # Shrink the DC-asymmetry tilt: the midpoint should serve both breeds, not just the globally more generic one.
        asym=np.clip(.55*(D@rad+db/gain)/spread,-.8,.8)
        phi=np.exp(-asym**2/2)/np.sqrt(2*np.pi)
        slope+=mass*(2*ndtr(asym)-1)
        targetQ=(np.sqrt(2)*phi/spread)[:,None]*outerrows(V)
        radiustarget=2*phi*spread
        Y+=mass*(targetQ@Q.T+np.outer(radiustarget,rad))
    C=np.linalg.solve(G,Y.T).T
    if diagnostic:
        print('contrast slope',slope)
        print('midpoint, correction, diff norms\n',np.array([np.linalg.norm(X,axis=1) for X in (M,C,D)]).T)
        for mass,(rad,L,Q) in descs:
            V=D@L; n=np.linalg.norm(V,axis=1)
            u=outerrows(V/n[:,None])
            print('metric',mass,'signed leakage / contrast norm',np.linalg.norm(C@L,axis=1)/n)
            print('contrast outer product loading / norm',np.einsum('ij,ij->i',C@Q,u)/n)
        print('within-pair Gram eigenvalues',np.linalg.eigvalsh(D@K@D.T))
    return M,mb,D,db,C,slope,K,radial
''')
exec(open('/work/merge.py').read())
np.set_printoptions(precision=3,suppress=True,linewidth=150)
M,mb,D,db,C,a,K,rad=make_merge(W,True)
X=M-M.mean(0)
for label,K0 in [('euclidean',np.eye(128)),('filter',K)]:
 E=D@K0@D.T; F=X@K0@D.T
 removed=F@np.linalg.solve(E+np.eye(len(D))*np.mean(np.diag(E))*1.5,D)
 norm=lambda Z: np.einsum('ij,ij->i', Z@K0,Z)**.5
 print(label,'regularized within-pair projection / group norm',norm(removed)/norm(X))
