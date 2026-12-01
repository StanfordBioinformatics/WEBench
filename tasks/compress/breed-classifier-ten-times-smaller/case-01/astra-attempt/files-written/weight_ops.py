
import numpy as np
from scipy.linalg import eigh

def operator_metric(src, dst, in_hw, out_hw, stride, length=1.5, white=.08):
    # Each support element is a list of (dy,dx,coefficient).
    # Inner products of zero-padded shift operators under a fixed spatial metric.
    supports = src + dst
    n = len(supports)
    G = np.zeros((n,n))
    H,W = in_hw
    OH,OW = out_hw
    oy,ox = np.mgrid[:OH,:OW]
    oy,ox = oy.ravel()*stride,ox.ravel()*stride
    for a,sa in enumerate(supports):
        for b in range(a+1):
            val = 0.
            for dy,dx,c in sa:
                va=(oy+dy>=0)&(oy+dy<H)&(ox+dx>=0)&(ox+dx<W)
                for ey,ex,d in supports[b]:
                    vb=(oy+ey>=0)&(oy+ey<H)&(ox+ex>=0)&(ox+ex<W)
                    r2=(dy-ey)**2+(dx-ex)**2
                    # A multiscale positive-definite coefficient-space metric.
                    cov = white*(r2==0)+(1-white)*(
                        .35*np.exp(-r2/(2*length**2))+
                        .65*np.exp(-np.sqrt(r2)/(2*length)))
                    val += c*d*cov*np.mean(va&vb)
            G[a,b]=G[b,a]=val
    ns=len(src)
    Q=G[ns:,ns:]
    cross=G[ns:,:ns]
    P=np.linalg.solve(Q+1e-7*np.eye(len(dst)),cross)
    return P,Q,G[:ns,:ns]

def atoms(ys,xs,footprint=((0,0,1.),)):
    return [[(y+dy,x+dx,c) for dy,dx,c in footprint] for y in ys for x in xs]

def spatial_design(lengths=(1.8,1.25,1.25,1.25,1.25,1.25),white=.08):
    a2=[(y,x,.25) for y in [0,1] for x in [0,1]]
    normal=atoms(range(-1,2),range(-1,2))
    cfg=[
      (atoms(range(-1,2),range(-2,3)),atoms([-2,0,2],[-2,0,2],a2),(64,64),(32,32),2),
      (atoms(range(-2,3),range(-1,2)),normal,(32,32),(16,16),2),
      (atoms([-2,0,2],[-2,0,2]),normal,(16,16),(16,16),1),
      (atoms([-2,0,2],[-2,0,2],a2),normal,(16,16),(8,8),2),
      (atoms([0],range(-3,4)),normal,(8,8),(8,8),1),
      (atoms(range(-3,4),[0],a2),normal,(8,8),(4,4),2)
    ]
    return [operator_metric(*c,length=l,white=white) for c,l in zip(cfg,lengths)]

def expand_group(w,groups):
    if groups==1:return w.copy()
    O,I,h,v=w.shape
    full=np.zeros((O,I*groups,h,v))
    for g in range(groups):
        full[g*(O//groups):(g+1)*(O//groups),g*I:(g+1)*I]=w[g*(O//groups):(g+1)*(O//groups)]
    return full
