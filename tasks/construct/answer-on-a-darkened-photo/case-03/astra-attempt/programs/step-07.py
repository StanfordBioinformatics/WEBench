# WHY: Define weight-only projection utilities and compress the first two convolutional blocks.
# No image is supplied to any network, and no network activation or output is computed.
from pathlib import Path
code = r'''
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq

Z=np.load("/work/source_weights.npz")
CENT=np.load("/work/weight_centers.npz")
GEO=np.load("/work/input_geometry.npz")
SQ2PI=np.sqrt(2*np.pi)

def phi(t): return np.exp(-.5*np.asarray(t)**2)/SQ2PI
def normal_mean(b,s):
    s=np.maximum(s,1e-8)
    return s*phi(b/s)+b*ndtr(b/s)
def scale_from_center(m,b):
    m=np.asarray(m); b=np.asarray(b)
    out=np.empty_like(m,dtype=float)
    for i,(mi,bi) in enumerate(zip(m.flat,b.flat)):
        mi=max(float(mi),max(0,float(bi))+1e-4)
        out.flat[i]=brentq(lambda s: float(normal_mean(bi,s)-mi),1e-6,30)
    return out
def bias_from_center(m,s):
    out=np.empty_like(np.asarray(m),dtype=float)
    for i,(mi,si) in enumerate(zip(np.asarray(m).flat,np.asarray(s).flat)):
        mi=max(float(mi),.001); si=max(float(si),1e-6)
        out.flat[i]=brentq(lambda b:float(normal_mean(b,si)-mi),-30*si-30,30*si+30)
    return out

def poly_metric(G,na=None,nb=None):
    # A fixed PSD polynomial geometry on normalized filter tensors.
    # This is a weight-space metric, not a Gram matrix of measured activations.
    if na is None: na=np.sqrt(np.maximum(np.diag(G),1e-12))
    if nb is None: nb=na
    scale=na[:,None]*nb[None,:]
    r=np.clip(G/np.maximum(scale,1e-12),-1,1)
    a1=.25; a2=1/(4*np.pi); a4=1/(48*np.pi)
    a8=.5-1/(2*np.pi)-a1-a2-a4
    return scale*(a1*r+a2*r*r+a4*r**4+a8*r**8)

def representatives(Kss,Ksc,Kcc,k,importance=None,ridge=.008):
    n=Kss.shape[0]; nc=Kcc.shape[0]
    if importance is None: importance=np.ones(n)
    importance=np.asarray(importance)
    importance=importance/np.maximum(importance.mean(),1e-20)
    chosen=[]; remaining=np.ones(nc,bool)
    regularizer=ridge*np.maximum(np.diag(Kcc),np.mean(np.diag(Kcc))*.05)
    for _ in range(k):
        if chosen:
            M=Kcc[np.ix_(chosen,chosen)]+np.diag(regularizer[chosen])
            cross=Ksc[:,chosen]@np.linalg.solve(M,Kcc[chosen,:])
            res=Ksc-cross
            den=np.diag(Kcc)+regularizer-np.sum(Kcc[:,chosen]*np.linalg.solve(M,Kcc[chosen,:]).T,axis=1)
        else:
            res=Ksc.copy(); den=np.diag(Kcc)+regularizer
        gain=np.sum(importance[:,None]*res*res,axis=0)/np.maximum(den,1e-12)
        gain[~remaining]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j); remaining[j]=False
    M=Kcc[np.ix_(chosen,chosen)]+np.diag(regularizer[chosen])
    D=np.linalg.solve(M,Ksc[:,chosen].T).T
    err=np.sum(importance*(np.diag(Kss)-2*np.sum(D*Ksc[:,chosen],1)+np.einsum("ij,jk,ik->i",D,Kcc[np.ix_(chosen,chosen)],D)))
    total=np.sum(importance*np.diag(Kss))
    return np.array(chosen),D,float(err/max(total,1e-20))

def channel_importance(w):
    return np.sum(w*w,axis=(0,2,3))
def photo_cov(coordsA,coordsB):
    # coords are (channel,y,x); metric parameters were inferred from weight norms.
    A=np.asarray(coordsA); B=np.asarray(coordsB)
    dist=np.sqrt(np.sum((A[:,None,1:]-B[None,:,1:])**2,axis=2))
    same=(A[:,None,0]==B[None,:,0]).astype(float)
    C=np.zeros_like(dist)
    coef=GEO["coef"]
    for j,ell in enumerate(GEO["lengths"]):
        R=np.exp(-dist/ell)
        C+=R*(coef[2*j]/3+coef[2*j+1]*(same-1/3))
    return C
def conv1_patch_gram(w,positionsA,positionsB=None):
    if positionsB is None: positionsB=positionsA
    # Contract shifted filter tensors with a stationary metric; this is not convolution on an image.
    n=w.shape[0]; F=w.reshape(n,-1)
    base=np.array([(c,y,x) for c in range(3) for y in range(-1,2) for x in range(-1,2)])
    blocks={}
    out=np.empty((n,len(positionsA),n,len(positionsB)))
    for ia,(ya,xa) in enumerate(positionsA):
        for ib,(yb,xb) in enumerate(positionsB):
            d=(2*(yb-ya),2*(xb-xa))
            if d not in blocks:
                other=base.copy(); other[:,1]+=d[0]; other[:,2]+=d[1]
                blocks[d]=F@photo_cov(base,other)@F.T
            out[:,ia,:,ib]=blocks[d]
    return out.reshape(n*len(positionsA),n*len(positionsB))

def first_two():
    mu=GEO["mu"]; C=GEO["covariance"]
    w=Z["conv1_w"]; b=Z["conv1_b"]; dc=w.sum((2,3))
    var=np.diag(C).reshape(3,15)[:,0]
    dark_slope=1+.5*mu
    dark_shift=-1+.25*(var-mu*mu)
    mu_dark=dark_slope*mu+dark_shift
    fullcoords=np.array([(c,y,x) for c in range(3) for y in range(-1,2) for x in range(-2,3)])
    inside=np.where(np.abs(fullcoords[:,2])<=1)[0]
    Cs=C[np.ix_(inside,inside)]
    Wg=(w*dark_slope[None,:,None,None]).reshape(32,-1)
    bg=b+dc@dark_shift
    wp=Wg@C[:,inside]@np.linalg.inv(Cs+1e-6*np.eye(27))
    bp=bg+Wg@np.repeat(mu,15)-wp@np.repeat(mu,9)
    gs=Wg@C@Wg.T
    gp=wp@Cs@wp.T
    cross=Wg@C[:,inside]@wp.T
    # Account geometrically for the part of the square not expressible by the affine input map.
    quadratic=.125*w.reshape(32,-1)@(C*C)@w.reshape(32,-1).T
    gs=gs+quadratic
    beta=bg+Wg@np.repeat(mu,15)
    betap=bp+wp@np.repeat(mu,9)
    Gss=gs+np.outer(beta,beta)
    Gcc=gp+np.outer(betap,betap)
    Gsc=cross+np.outer(beta,betap)
    ns=np.sqrt(np.diag(Gss)); nc=np.sqrt(np.diag(Gcc))
    Kss=poly_metric(Gss); Kcc=poly_metric(Gcc); Ksc=poly_metric(Gsc,ns,nc)
    sel1,D1,err1=representatives(Kss,Ksc,Kcc,16,channel_importance(Z["conv2_w"]))
    w1=wp[sel1].reshape(16,3,3,3); b1=bp[sel1]
    sigma_old=GEO["sigma1"]
    # Declared first-order normalization corrections, derived from weights.
    m1=np.maximum(.015,CENT["m1"]+.5*(beta-GEO["beta1"])+(np.sqrt(np.diag(gs))-sigma_old)/SQ2PI)
    m1s=np.maximum(.01,m1[sel1]+(np.sqrt(np.diag(gp))[sel1]-np.sqrt(np.diag(gs))[sel1])/SQ2PI)
    delta1=m1-D1@m1s
    w2=np.einsum("oihw,ij->ojhw",Z["conv2_w"],D1)
    b2=Z["conv2_b"]+Z["conv2_w"].sum((2,3))@delta1
    pos=np.array([(y,x) for y in range(-2,3) for x in range(-1,2)])
    smallpos=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    Gpatch=conv1_patch_gram(w1,pos)
    Kpatch=poly_metric(Gpatch)
    ii=np.array([i for c in range(16) for i in range(c*15,(c+1)*15) if abs(pos[i%15,0])<=1])
    Ks=Kpatch[np.ix_(ii,ii)]
    proj=Kpatch[:,ii]@np.linalg.inv(Ks+1e-4*np.mean(np.diag(Ks))*np.eye(len(ii)))
    a=w2.reshape(64,-1)
    ap=a@proj
    bp2=b2+w2.sum((2,3))@m1s-ap.reshape(64,16,3,3).sum((2,3))@m1s
    bet2=b2+w2.sum((2,3))@m1s
    g2=a@Kpatch@a.T
    g2p=ap@Ks@ap.T
    g2c=a@Kpatch[:,ii]@ap.T
    g2s=g2+np.outer(bet2,bet2); g2cp=g2p+np.outer(bet2,bet2); g2cross=g2c+np.outer(bet2,bet2)
    K2s=poly_metric(g2s); K2c=poly_metric(g2cp)
    K2sc=poly_metric(g2cross,np.sqrt(np.diag(g2s)),np.sqrt(np.diag(g2cp)))
    sel2,D2,err2=representatives(K2s,K2sc,K2c,32,channel_importance(Z["conv3_w"]))
    wc2=ap[sel2].reshape(32,16,3,3); bc2=bp2[sel2]
    m2=np.maximum(.015,CENT["m2"]+.5*(bet2-CENT["beta2"]))
    m2s=np.maximum(.01,m2[sel2]+(np.sqrt(np.diag(g2p))[sel2]-np.sqrt(np.diag(g2))[sel2])/SQ2PI)
    C2=poly_metric(g2p[np.ix_(sel2,sel2)])
    # Spatial length from tensor inner products of shifted second-layer filters.
    norms1=np.sqrt(np.diag(conv1_patch_gram(w1,smallpos)))
    w2flat=wc2.reshape(32,-1)
    g20=w2flat@poly_metric(conv1_patch_gram(w1,smallpos))@w2flat.T
    nc2=np.sqrt(np.maximum(np.diag(g20),1e-12))
    spatial=[]
    for dy,dx in [(1,0),(0,1),(1,1),(2,0),(0,2)]:
        shifted=smallpos+np.array([2*dy,2*dx])
        crossg=conv1_patch_gram(w1,smallpos,shifted)
        crossk=poly_metric(crossg,norms1,norms1)
        cpre=w2flat@crossk@w2flat.T
        cpost=poly_metric(cpre,nc2,nc2)
        rho=float(np.mean(np.diag(cpost)/np.maximum(np.diag(C2),1e-12)))
        spatial.append((np.hypot(dy,dx),rho))
    ell=float(np.median([d/-np.log(np.clip(r,.08,.95)) for d,r in spatial]))
    ell=float(np.clip(ell,.5,5))
    print("c1 selected",sel1.tolist(),"tensor-geometry error",round(err1,4))
    print("c2 selected",sel2.tolist(),"tensor-geometry error",round(err2,4))
    print("second-layer spatial metric",spatial,"length",round(ell,3))
    print("centering ranges",[(n,np.round([a.min(),np.median(a),a.max()],3)) for n,a in [("m1",m1),("m1s",m1s),("m2",m2),("m2s",m2s)]])
    np.savez("/work/early_blocks.npz",c1_w=w1,c1_b=b1,c2_w=wc2,c2_b=bc2,
             D1=D1,D2=D2,m1=m1,m1s=m1s,m2=m2,m2s=m2s,C2=C2,ell2=ell,
             sel1=sel1,sel2=sel2)
'''
Path("/work/construct.py").write_text(code)
import sys
sys.path.insert(0,"/work")
import construct
construct.first_two()
