
import numpy as np
from scipy.linalg import eigh
from scipy.optimize import nnls
Z=np.load("/work/source_weights.npz")
S=np.load("/work/weight_stats.npz")

def positions(kh,kw,dilation=1):
    yy,xx=np.mgrid[:kh,:kw]
    return np.stack([(yy.ravel()-kh//2)*dilation,
                     (xx.ravel()-kw//2)*dilation],1).astype(float)

def spatial(p,q=None,ell=1.5):
    if q is None: q=p
    return np.exp(-np.sqrt(np.sum((p[:,None]-q[None,:])**2,2))/ell)

def psdroot(a):
    e,v=eigh((a+a.T)*.5)
    return (v*np.sqrt(np.maximum(e,1e-10)))@v.T

def gram(w,C,ell=1.5,pos=None):
    a=w.reshape(w.shape[0],w.shape[1],-1)
    if pos is None: pos=positions(*w.shape[2:])
    K=spatial(pos,ell=ell)
    return np.einsum("oik,ij,kl,pjl->op",a,C,K,a,optimize=True)

def corr(G):
    d=np.sqrt(np.maximum(np.diag(G),1e-12))
    return np.clip(G/(d[:,None]*d[None,:]),-1,1)

def rectmetric(G):
    r=corr(G)
    return .75*r+.25*r*r

def covmetric(G,scale):
    return rectmetric(G)*scale[:,None]*scale[None,:]

def dc(w,size=8,dilation=1):
    kh,kw=w.shape[2:]
    f=np.outer(1-np.abs((np.arange(kh)-kh//2)*dilation)/size,
               1-np.abs((np.arange(kw)-kw//2)*dilation)/size)
    return (w*f).sum((2,3))

def full4():
    a=np.zeros((96,96,3,3))
    for g in range(4):
        a[g*24:(g+1)*24,g*24:(g+1)*24]=Z["conv4_w"][g*24:(g+1)*24]
    return a

def project(w,kh=3,kw=3,ell=1.5,pos=None):
    # Least-squares projection BETWEEN KERNEL TENSORS in a fixed spatial metric,
    # constrained to preserve each channel's DC coefficient.
    if pos is None: pos=positions(*w.shape[2:])
    target=positions(kh,kw)
    K=spatial(target,ell=ell)+np.eye(kh*kw)*.02
    J=spatial(pos,target,ell=ell)
    P=np.linalg.solve(K,J.T).T
    q=np.linalg.solve(K,np.ones(kh*kw)); q/=q.sum()
    P+=(1-P.sum(1))[:,None]*q[None,:]
    a=w.reshape(w.shape[0],w.shape[1],-1)@P
    return a.reshape(w.shape[0],w.shape[1],kh,kw)

def poolkernel(w):
    # Fixed linear average surrogate for the source's 2x2 pooling footprint.
    a=np.zeros((w.shape[0],w.shape[1],6,6))
    for iy in range(3):
        for ix in range(3):
            for dy in range(2):
                for dx in range(2):
                    a[:,:,2*iy+dy,2*ix+dx]+=w[:,:,iy,ix]/4
    yy,xx=np.mgrid[:6,:6]
    p=np.stack([yy.ravel()-2.5,xx.ravel()-2.5],1)
    return a,p

def select_gram(G,scales,importance,k,mode="gram"):
    K=rectmetric(G)
    weights=np.maximum(importance*scales,1e-8)
    weights/=np.linalg.norm(weights)
    R=K.copy(); chosen=[]
    for _ in range(k):
        d=np.maximum(np.diag(R),1e-10)
        gain=(weights[:,None]**2*R**2).sum(0)/d
        gain[chosen]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j)
        u=R[:,j].copy()
        R-=np.outer(u,u)/d[j]
        R=(R+R.T)*.5
    ids=np.array(chosen)
    if mode=="gram":
        P=K[:,ids]@np.linalg.inv(K[np.ix_(ids,ids)]+.03*np.eye(k))
        P*=scales[:,None]/np.maximum(scales[ids][None,:],1e-8)
    else:
        # Positive reconstruction of WEIGHT vectors in their Gram metric.
        root=psdroot(G)
        P=np.stack([nnls(root[ids].T,root[i],maxiter=1000)[0]
                    for i in range(len(G))])
    P[ids]=np.eye(k)
    return ids,P

def smooth_coeff(mu,tau):
    r=np.sqrt(mu*mu+np.maximum(tau,1e-8)**2)
    return .5*(mu+r), .5*(1+mu/r)

def adjoint(A,w):
    # Transpose convolution acting on COEFFICIENT TENSORS, not image activations.
    r,co,H,W=A.shape
    out=np.zeros((r,w.shape[1],H,W))
    kh,kw=w.shape[2:]
    for iy in range(kh):
        dy=iy-kh//2
        yo=slice(max(0,-dy),min(H,H-dy))
        yi=slice(max(0,dy),min(H,H+dy))
        for ix in range(kw):
            dx=ix-kw//2
            xo=slice(max(0,-dx),min(W,W-dx))
            xi=slice(max(0,dx),min(W,W+dx))
            out[:,:,yi,xi]+=np.einsum("rohw,oi->rihw",A[:,:,yo,xo],w[:,:,iy,ix],optimize=True)
    return out

def map_channels(A,P):
    return np.einsum("rohw,oi->rihw",A,P,optimize=True)

def geometry():
    m1,m2,m3,m4,m5=[S[f"m{i}"] for i in range(1,6)]
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    G1=gram(Z["conv1_w"],rgb,ell=2)
    C1=covmetric(G1,1.46*m1)
    G2=gram(Z["conv2_w"],C1,ell=1.5)
    C2=covmetric(G2,1.46*m2)
    wp,pp=poolkernel(Z["conv3_w"])
    G3=gram(wp,C2,ell=1.5,pos=pp)
    C3=covmetric(G3,m3)
    w4=full4()
    R4=w4.copy(); R4[:,:,1,1]+=np.eye(96)
    R4dc=dc(R4)
    mu4=R4dc@m3+Z["conv4_b"]
    D4=np.clip(m4/np.maximum(2*m4-mu4,1e-5),.5,1)
    G4=gram(R4,C3,ell=1.5)
    C4=covmetric(G4,m4)
    G5=gram(Z["conv5_w"],C4,ell=1.5)
    C5=covmetric(G5,1.46*m5)
    G6=gram(Z["conv6_w"],C5,ell=1.5)
    mu6=dc(Z["conv6_w"])@m5+Z["conv6_b"]
    m6,D6=smooth_coeff(mu6,np.sqrt(2/np.pi)*np.sqrt(np.maximum(np.diag(G6),1e-10)))
    C6=covmetric(G6,1.46*m6)
    p=positions(8,8)
    poolfactor=float(spatial(p,ell=2.5).mean())
    Cg=poolfactor*C6
    tilt=(1-poolfactor)*(C6@Z["attn_q"])
    mg=m6+tilt
    muH=Z["fc1_w"]@mg+Z["fc1_b"]
    GH=Z["fc1_w"]@Cg@Z["fc1_w"].T
    mh,DH=smooth_coeff(muH,np.sqrt(2/np.pi)*np.sqrt(np.maximum(np.diag(GH),1e-10)))
    V=Z["fc2_w"]-Z["fc2_w"].mean(0)
    vb=Z["fc2_b"]-Z["fc2_b"].mean()
    L6=(V*DH)@Z["fc1_w"]
    L5=(L6*D6)@dc(Z["conv6_w"])
    L3=(L5*.5)@dc(Z["conv5_w"])@(D4[:,None]*R4dc)
    # Blend direct outgoing norms and signed class-directed norms.
    def blend(local,global_):
        a=np.linalg.norm(local,axis=0)
        b=np.linalg.norm(global_,axis=0)
        return np.sqrt((a/np.maximum(np.mean(a),1e-10))*
                       (.25+.75*b/np.maximum(np.mean(b),1e-10)))
    I3=blend(dc(Z["conv5_w"])@(D4[:,None]*R4dc),L3)
    L2=(L3*.8)@dc(Z["conv3_w"],16,2)
    I2=blend(dc(Z["conv3_w"],16,2),L2)
    L1=(L2*.5)@dc(Z["conv2_w"],32)
    I1=blend(dc(Z["conv2_w"],32),L1)
    I5=blend(dc(Z["conv6_w"]),L5)
    I6=blend(Z["fc1_w"],L6)
    return dict(m1=m1,m2=m2,m3=m3,m4=m4,m5=m5,m6=m6,
                C1=C1,C2=C2,C3=C3,C4=C4,C5=C5,C6=C6,Cg=Cg,
                G1=G1,G2=G2,G3=G3,G4=G4,G5=G5,G6=G6,GH=GH,
                D4=D4,D6=D6,DH=DH,muH=muH,mh=mh,mg=mg,tilt=tilt,
                I1=I1,I2=I2,I3=I3,I5=I5,I6=I6,L6=L6,V=V,vb=vb,
                R4=R4,R4dc=R4dc,poolfactor=np.array(poolfactor))

def front(g,mode):
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    w1=project(Z["conv1_w"],ell=2)
    G1p=gram(w1,rgb,ell=2)
    scale=np.clip(np.sqrt(np.diag(g["G1"])/np.maximum(np.diag(G1p),1e-12)),.65,2)
    w1*=scale[:,None,None,None]
    G1p=gram(w1,rgb,ell=2)
    i1,P1=select_gram(G1p,g["m1"],g["I1"],16,mode)
    # Least-squares affine component of x+x^2/4-1 on [-2,2].
    b1=Z["conv1_b"]-(2/3)*dc(w1,64).sum(1)
    n={"c1_w":w1[i1],"c1_b":b1[i1]}
    w2=np.einsum("oihw,ij->ojhw",Z["conv2_w"],P1,optimize=True)
    w2=project(w2,ell=1.5)
    C1s=g["C1"][np.ix_(i1,i1)]
    G2p=gram(w2,C1s)
    scale=np.clip(np.sqrt(np.diag(g["G2"])/np.maximum(np.diag(G2p),1e-12)),.65,2)
    w2*=scale[:,None,None,None]
    G2p=gram(w2,C1s)
    i2,P2=select_gram(G2p,g["m2"],g["I2"],32,mode)
    mu2=dc(Z["conv2_w"],32)@g["m1"]+Z["conv2_b"]
    b2=mu2-dc(w2,32)@g["m1"][i1]
    n.update(c2_w=w2[i2],c2_b=b2[i2])
    wp,pp=poolkernel(Z["conv3_w"])
    wp=np.einsum("oihw,ij->ojhw",wp,P2,optimize=True)
    w3=project(wp,ell=1.5,pos=pp)
    C2s=g["C2"][np.ix_(i2,i2)]
    G3p=gram(w3,C2s)
    scale=np.clip(np.sqrt(np.diag(g["G3"])/np.maximum(np.diag(G3p),1e-12)),.65,2)
    w3*=scale[:,None,None,None]
    G3p=gram(w3,C2s)
    i3,P3=select_gram(G3p,g["m3"],g["I3"],48,mode)
    # Fixed smoothed-rectifier inverse supplies a max-pooling baseline shift.
    mu3=g["m3"]-np.diag(G3p)/(2*np.pi*np.maximum(g["m3"],1e-6))
    b3=mu3-dc(w3,16)@g["m2"][i2]
    n.update(c3_w=w3[i3],c3_b=b3[i3])
    extra=dict(i1=i1,i2=i2,i3=i3,P1=P1,P2=P2,P3=P3,
               C3s=g["C3"][np.ix_(i3,i3)],m3s=g["m3"][i3])
    print(mode,"front selections",i1.tolist(),i2.tolist(),i3.tolist())
    print(mode,"front weight/bias ranges",
          [(k,round(float(v.min()),3),round(float(v.max()),3)) for k,v in n.items()])
    return n,extra

def head_selection(g,count,mode):
    importance=np.linalg.norm(g["V"],axis=0)
    # The scale is a weight-derived preactivation spread, not measured features.
    scales=np.sqrt(np.maximum(np.diag(g["GH"]),1e-10))*np.sqrt(np.maximum(g["DH"],.02))
    return select_gram(g["GH"],scales,importance,count,mode)

def pool_coeff(rows):
    return rows[:,:,None,None]*np.ones((1,1,8,8))/64

def head_logits(g,ids,P):
    F=g["V"]@P
    b=g["vb"]+g["V"]@g["mh"]-F@g["mh"][ids]
    return F,b

def conv5_bottleneck(g,e,mode):
    B=(dc(Z["conv5_w"])@(g["D4"][:,None]*g["R4dc"]))@e["P3"]
    G=B@e["C3s"]@B.T
    target=np.sqrt(2*np.pi)*g["m5"]
    scale=np.clip(target/np.sqrt(np.maximum(np.diag(G),1e-10)),.5,2)
    B*=scale[:,None]
    G=B@e["C3s"]@B.T
    ids,P=select_gram(G,g["m5"],g["I5"],16,mode)
    mu5=dc(Z["conv5_w"])@g["m4"]+Z["conv5_b"]
    b=mu5-B@e["m3s"]
    return B[ids,:,None,None],b[ids],ids,P

def retained_head(g,n,e,mode):
    n=dict(n)
    c4,b4,i5,P5=conv5_bottleneck(g,e,mode)
    ids,P=head_selection(g,48,mode)
    A=pool_coeff(Z["fc1_w"][ids]*g["D6"])
    A=adjoint(A,Z["conv6_w"])
    A=map_channels(A,P5)
    fb=g["muH"][ids]-np.einsum("rihw,i->r",A,g["m5"][i5])
    f2,b2=head_logits(g,ids,P)
    n.update(c4_w=c4,c4_b=b4,f1_w=A.reshape(48,1024),f1_b=fb,f2_w=f2,f2_b=b2)
    return n

def retained_late(g,n,e,mode):
    n=dict(n)
    c4,b4,i5,P5=conv5_bottleneck(g,e,mode)
    ids,P=select_gram(g["G6"],g["m6"],g["I6"],48,mode)
    A=pool_coeff(np.eye(128)[ids]*g["D6"])
    A=adjoint(A,Z["conv6_w"])
    A=map_channels(A,P5)
    fb=g["m6"][ids]-np.einsum("rihw,i->r",A,g["m5"][i5])
    f2=g["L6"]@P
    b2=g["vb"]+g["V"]@g["mh"]-f2@g["m6"][ids]
    n.update(c4_w=c4,c4_b=b4,f1_w=A.reshape(48,1024),f1_b=fb,f2_w=f2,f2_b=b2)
    return n

def spectral_tail(g,n,e,mode):
    n=dict(n)
    ids,P=head_selection(g,48,mode)
    A=pool_coeff(Z["fc1_w"][ids]*g["D6"])
    A=adjoint(A,Z["conv6_w"])
    A*=.5
    A=adjoint(A,Z["conv5_w"])
    A*=g["D4"][None,:,None,None]
    A=adjoint(A,g["R4"])
    A=map_channels(A,e["P3"])
    # Weighted SVD across input CHANNELS. Spatial coefficients remain in f1.
    rows=A.transpose(0,2,3,1).reshape(-1,48)
    m=e["m3s"]
    salience=np.linalg.norm((g["V"]@P),axis=0)
    weighted=rows*m[None,:]
    weighted*=np.repeat(np.sqrt(salience+1e-5),64)[:,None]
    _,sv,Vt=np.linalg.svd(weighted,full_matrices=False)
    B=np.vstack([np.ones(48),Vt[:15]-Vt[:15].min(1,keepdims=True)])
    B/=m[None,:]
    B/=np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-8)
    BC=B@e["C3s"]@B.T
    coeff=rows@e["C3s"]@B.T@np.linalg.pinv(BC,rcond=1e-9)
    Anew=coeff.reshape(48,8,8,16).transpose(0,3,1,2)
    baseline=B@m
    fb=g["muH"][ids]-np.einsum("rihw,i->r",Anew,baseline)
    f2,b2=head_logits(g,ids,P)
    n.update(c4_w=B[:,:,None,None],c4_b=np.zeros(16),
             f1_w=Anew.reshape(48,1024),f1_b=fb,f2_w=f2,f2_b=b2)
    print(mode,"tail channel-factor energy",float(np.sum(sv[:15]**2)/np.sum(sv**2)))
    return n

def save_candidate(name,n):
    n={k:np.ascontiguousarray(v,dtype=np.float64) for k,v in n.items()}
    shapes=dict(c1_w=(16,3,3,3),c1_b=(16,),c2_w=(32,16,3,3),c2_b=(32,),
                c3_w=(48,32,3,3),c3_b=(48,),c4_w=(16,48,1,1),c4_b=(16,),
                f1_w=(48,1024),f1_b=(48,),f2_w=(10,48),f2_b=(10,))
    assert set(n)==set(shapes)
    assert all(n[k].shape==v and np.all(np.isfinite(n[k])) for k,v in shapes.items())
    np.savez("/work/"+name+".npz",**n)
    print(name,"parameters",sum(a.size for a in n.values()),
          "max magnitude",max(float(np.abs(a).max()) for a in n.values()))

def select_even(G,scales,importance,k):
    K=corr(G)**2
    weights=np.maximum(scales*importance,1e-10)
    weights/=np.linalg.norm(weights)
    R=K.copy(); chosen=[]
    for _ in range(k):
        d=np.maximum(np.diag(R),1e-10)
        gain=(weights[:,None]**2*R**2).sum(0)/d
        gain[chosen]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j)
        u=R[:,j].copy()
        R-=np.outer(u,u)/d[j]
        R=(R+R.T)*.5
    ids=np.array(chosen)
    P=K[:,ids]@np.linalg.inv(K[np.ix_(ids,ids)]+.03*np.eye(k))
    P*=scales[:,None]/np.maximum(scales[ids][None,:],1e-10)
    P[ids]=np.eye(k)
    captured=1-float(np.sum(weights**2*np.maximum(np.diag(R),0))/np.sum(weights**2))
    return ids,P,captured

def residual_factor(g,n,e):
    n=dict(n)
    # Seven conv5-derived rectifiers model nonlinear residual directions.
    B=(dc(Z["conv5_w"])@(g["D4"][:,None]*g["R4dc"]))@e["P3"]
    G=B@e["C3s"]@B.T
    B*=np.clip(np.sqrt(2*np.pi)*g["m5"]/np.sqrt(np.maximum(np.diag(G),1e-10)),.5,2)[:,None]
    G=B@e["C3s"]@B.T
    i5,P5,cap5=select_even(G,g["m5"],g["I5"],7)
    mu5=dc(Z["conv5_w"])@g["m4"]+Z["conv5_b"]
    Bnon=B[i5]
    bnon=mu5[i5]-Bnon@e["m3s"]

    A5=adjoint(pool_coeff(Z["fc1_w"]*g["D6"]),Z["conv6_w"])
    A3=adjoint(A5*.5,Z["conv5_w"])
    A3*=g["D4"][None,:,None,None]
    A3=adjoint(A3,g["R4"])
    A3=source_to_front(A3,e)
    Anon=map_channels(A5,P5)
    # Subtract each retained rectifier's affine part, avoiding double counting.
    Acorr=A3-np.einsum("rihw,ij->rjhw",Anon*.5,Bnon,optimize=True)
    rows=Acorr.transpose(0,2,3,1).reshape(-1,48)
    m=e["m3s"]
    salience=np.linalg.norm(g["V"],axis=0)
    weighted=rows*m[None,:]*np.repeat(np.sqrt(salience+1e-5),64)[:,None]
    _,sv,Vt=np.linalg.svd(weighted,full_matrices=False)
    # Eight signed spectral directions plus a shared positive direction:
    # all nine implemented c4 weight rows are nonnegative.
    Blin=np.vstack([np.ones(48),Vt[:8]-Vt[:8].min(1,keepdims=True)])
    Blin/=m[None,:]
    Blin/=np.linalg.norm(Blin,axis=1,keepdims=True)
    BC=Blin@e["C3s"]@Blin.T
    coeff=rows@e["C3s"]@Blin.T@np.linalg.pinv(BC,rcond=1e-9)
    Alin=coeff.reshape(128,8,8,9).transpose(0,3,1,2)
    M=np.concatenate([Alin,Anon],axis=1).reshape(128,1024)
    c4=np.vstack([Blin,Bnon])[:,:,None,None]
    c4b=np.r_[np.zeros(9),bnon]
    baseline_channels=np.r_[Blin@m,g["m5"][i5]]
    baseline=np.repeat(baseline_channels,64)

    # Thirty-eight head rectifiers, selected with an even polynomial weight metric.
    scales=.6*np.sqrt(np.maximum(np.diag(g["GH"]),1e-12))*np.sqrt(g["DH"]*(1-g["DH"]))
    ih,Ph,caph=select_even(g["GH"],scales,np.linalg.norm(g["V"],axis=0),38)
    Fnon=g["V"]@Ph
    L=(g["V"]*g["DH"])@M-(Fnon*g["DH"][ih])@M[ih]
    # Ten additional units carry the affine logit correction exactly.
    # Class centering makes its rank at most nine; nonnegative encoding keeps
    # these ten ReLUs identically linear on the nonnegative c4 outputs.
    L=L-L.mean(0,keepdims=True)
    minima=L[:9].min(1)
    linear_rows=np.vstack([L[:9]-minima[:,None],np.ones(1024)])
    Flin=np.zeros((10,10))
    Flin[:9,:9]=np.eye(9)
    Flin[9,:9]=-1
    Flin[:9,9]=minima
    Flin[9,9]=-minima.sum()
    f1=np.vstack([M[ih],linear_rows])
    f1b=np.r_[g["muH"][ih]-M[ih]@baseline,np.zeros(10)]
    f2=np.hstack([Fnon,Flin])
    f2b=g["vb"]+g["V"]@g["mh"]-Fnon@g["mh"][ih]-L@baseline
    n.update(c4_w=c4,c4_b=c4b,f1_w=f1,f1_b=f1b,f2_w=f2,f2_b=f2b)
    details=dict(conv5_ids=i5,head_ids=ih,
                 linear_energy=np.sum(sv[:8]**2)/np.sum(sv**2),
                 conv5_even_metric_capture=cap5,head_even_metric_capture=caph,
                 affine_encoding_error=np.linalg.norm(Flin@linear_rows-L)/np.linalg.norm(L))
    return n,details

def weighted_subset(C,Q,k,ridge=.01):
    C=(C+C.T)*.5
    R=C.copy(); chosen=[]
    for _ in range(k):
        d=np.maximum(np.diag(R),1e-14)
        gain=np.einsum("ij,ik,kj->j",R,Q,R,optimize=True)/d
        gain[chosen]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j)
        u=R[:,j].copy()
        R-=np.outer(u,u)/d[j]
        R=(R+R.T)*.5
    ids=np.array(chosen,dtype=int)
    if k==0:
        return ids,np.zeros((len(C),0)),C.copy()
    Css=C[np.ix_(ids,ids)]
    P=C[:,ids]@np.linalg.pinv(Css+ridge*np.diag(np.maximum(np.diag(Css),1e-12)),rcond=1e-10)
    P[ids]=np.eye(k)
    R=C-P@C[ids]-C[:,ids]@P.T+P@Css@P.T
    return ids,P,(R+R.T)*.5

def coeff_channel_gram(A,H,K):
    return np.einsum("rip,rs,pq,sjq->ij",A.reshape(A.shape[0],A.shape[1],-1),
                     H,K,A.reshape(A.shape[0],A.shape[1],-1),optimize=True)

def encode_basis(A,C,H,K,r):
    G=coeff_channel_gram(A,H,K)
    root=psdroot(C)
    ev,V=np.linalg.eigh(root@G@root)
    directions=V[:,::-1][:,:r].T@np.linalg.pinv(root,rcond=1e-9)
    common=np.ones((1,C.shape[0]))
    B=np.vstack([common,directions-directions.min(1,keepdims=True)]) if r else common
    B/=np.maximum(np.linalg.norm(B,axis=1,keepdims=True),1e-12)
    rows=A.transpose(0,2,3,1).reshape(-1,C.shape[0])
    coeff=rows@C@B.T@np.linalg.pinv(B@C@B.T,rcond=1e-10)
    reconstructed=coeff@B
    E=(rows-reconstructed).reshape(A.shape[0],8,8,C.shape[0]).transpose(0,3,1,2)
    error=float(np.sum(coeff_channel_gram(E,H,K)*C))
    mapped=coeff.reshape(A.shape[0],8,8,r+1).transpose(0,3,1,2)
    return B,mapped,max(error,0)

def optimized_residual_factor(g,n,e):
    n=dict(n)
    B=(dc(Z["conv5_w"])@(g["D4"][:,None]*g["R4dc"]))@e["P3"]
    G=B@e["C3s"]@B.T
    B*=np.clip(np.sqrt(2*np.pi)*g["m5"]/np.sqrt(np.maximum(np.diag(G),1e-10)),.5,2)[:,None]
    G=B@e["C3s"]@B.T
    C5even=(np.pi/2-1)*g["m5"][:,None]*g["m5"][None,:]*(corr(G)**2)
    A5=adjoint(pool_coeff(Z["fc1_w"]*g["D6"]),Z["conv6_w"])
    A3=adjoint(A5*.5,Z["conv5_w"])
    A3*=g["D4"][None,:,None,None]
    A3=source_to_front(adjoint(A3,g["R4"]),e)
    vd=g["V"]*g["DH"]
    H=vd.T@vd+np.diag(np.sum(g["V"]**2,axis=0)*g["DH"]*(1-g["DH"]))
    pos=positions(8,8)
    K3=spatial(pos,ell=1.5)
    K5=spatial(pos,ell=2.5)
    Q5=coeff_channel_gram(A5,H,K5)
    core_energy=float(np.sum(coeff_channel_gram(A3,H,K3)*e["C3s"]))
    even_energy=float(np.sum(Q5*C5even))
    table=[]; best=None
    for k in range(16):
        ids,P,R=weighted_subset(C5even,Q5,k)
        Anon=map_channels(A5,P)
        Acorr=A3-np.einsum("rihw,ij->rjhw",Anon*.5,B[ids],optimize=True)
        Blin,Alin,errlin=encode_basis(Acorr,e["C3s"],H,K3,15-k)
        erreven=max(float(np.sum(Q5*R)),0)
        loss=errlin+erreven
        table.append((k,errlin,erreven,loss))
        if best is None or loss<best[0]:
            best=(loss,k,ids,P,Blin,Alin,Anon)
    loss,k,i5,P5,Blin,Alin,Anon=best
    mu5=dc(Z["conv5_w"])@g["m4"]+Z["conv5_b"]
    Bnon=B[i5]; bnon=mu5[i5]-Bnon@e["m3s"]
    M=np.concatenate([Alin,Anon],axis=1).reshape(128,1024)
    c4=np.vstack([Blin,Bnon])[:,:,None,None]
    c4b=np.r_[np.zeros(16-k),bnon]
    baseline_channels=np.r_[Blin@e["m3s"],g["m5"][i5]]
    baseline=np.repeat(baseline_channels,64)
    hs=.6*np.sqrt(np.maximum(np.diag(g["GH"]),1e-12))*np.sqrt(g["DH"]*(1-g["DH"]))
    Ch=hs[:,None]*hs[None,:]*(corr(g["GH"])**2)
    ih,Ph,Rh=weighted_subset(Ch,g["V"].T@g["V"],38)
    Fnon=g["V"]@Ph
    L=(g["V"]*g["DH"])@M-(Fnon*g["DH"][ih])@M[ih]
    L-=L.mean(0,keepdims=True)
    minima=L[:9].min(1)
    linear_rows=np.vstack([L[:9]-minima[:,None],np.ones(1024)])
    Flin=np.zeros((10,10))
    Flin[:9,:9]=np.eye(9); Flin[9,:9]=-1
    Flin[:9,9]=minima; Flin[9,9]=-minima.sum()
    n.update(c4_w=c4,c4_b=c4b,
             f1_w=np.vstack([M[ih],linear_rows]),
             f1_b=np.r_[g["muH"][ih]-M[ih]@baseline,np.zeros(10)],
             f2_w=np.hstack([Fnon,Flin]),
             f2_b=g["vb"]+g["V"]@g["mh"]-Fnon@g["mh"][ih]-L@baseline)
    details=dict(conv5_ids=i5,head_ids=ih,nonlinear_c4_count=np.array(k),
                 allocation_objective=np.array(table),
                 core_metric_energy=np.array(core_energy),
                 even_metric_energy=np.array(even_energy),
                 retained_metric_fraction=np.array(1-loss/(core_energy+even_energy)),
                 head_even_residual_fraction=np.array(float(np.sum((g["V"].T@g["V"])*Rh)/
                                                            np.sum((g["V"].T@g["V"])*Ch))),
                 affine_encoding_error=np.array(np.linalg.norm(Flin@linear_rows-L)/np.linalg.norm(L)))
    return n,details

def adjoint_stride2(A,w,hin,win):
    r,co,H,W=A.shape
    out=np.zeros((r,w.shape[1],hin,win))
    kh,kw=w.shape[2:]
    for iy in range(kh):
        dy=iy-kh//2
        lo=max(0,int(np.ceil(-dy/2)))
        hi=min(H,int(np.ceil((hin-dy)/2)))
        if hi<=lo: continue
        yo=slice(lo,hi); yi=slice(2*lo+dy,2*hi+dy,2)
        for ix in range(kw):
            dx=ix-kw//2
            lx=max(0,int(np.ceil(-dx/2)))
            hx=min(W,int(np.ceil((win-dx)/2)))
            if hx<=lx: continue
            xo=slice(lx,hx); xi=slice(2*lx+dx,2*hx+dx,2)
            out[:,:,yi,xi]+=np.einsum("rohw,oi->rihw",A[:,:,yo,xo],w[:,:,iy,ix],optimize=True)
    return out

def coefficient_metric_separable(A,H,ell):
    R=psdroot(H)
    F=np.einsum("ab,bihw->aihw",R,A,optimize=True)
    sy=np.arange(A.shape[2])
    sx=np.arange(A.shape[3])
    Ry=psdroot(np.exp(-np.abs(sy[:,None]-sy[None,:])/ell))
    Rx=psdroot(np.exp(-np.abs(sx[:,None]-sx[None,:])/ell))
    F=np.einsum("aihw,hj,wk->aijk",F,Ry,Rx,optimize=True)
    F=F.transpose(1,0,2,3).reshape(A.shape[1],-1)
    return F@F.T

def source_front_metrics(g):
    vd=g["V"]*g["DH"]
    H=vd.T@vd+np.diag(np.sum(g["V"]**2,axis=0)*g["DH"]*(1-g["DH"]))
    A=adjoint(pool_coeff(Z["fc1_w"]*g["D6"]),Z["conv6_w"])
    A=adjoint(A*.5,Z["conv5_w"])
    A*=g["D4"][None,:,None,None]
    A3=adjoint(A,g["R4"])
    Q3=coefficient_metric_separable(A3,H,1.5)
    unpool=np.repeat(np.repeat(A3,2,axis=2),2,axis=3)*.8/4
    wd=np.zeros((96,64,5,5)); wd[:,:,::2,::2]=Z["conv3_w"]
    A2=adjoint(unpool,wd)
    Q2=coefficient_metric_separable(A2,H,1.5)
    A1=adjoint_stride2(A2*.5,Z["conv2_w"],32,32)
    Q1=coefficient_metric_separable(A1,H,1.5)
    result={}
    for l,Q in [(1,Q1),(2,Q2),(3,Q3)]:
        local=np.diag(g[f"I{l}"]**2)
        Q=.5*Q/np.trace(Q)+.5*local/np.trace(local)
        result[f"Q{l}"]=Q
    return result

def global_front(g,Q):
    ids=[]; Ps=[]
    for l,count in [(1,16),(2,32),(3,48)]:
        ii,P,R=weighted_subset(g[f"C{l}"],Q[f"Q{l}"],count)
        ids.append(ii); Ps.append(P)
    i1,i2,i3=ids; P1,P2,P3=Ps
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    w1=project(Z["conv1_w"],ell=2)
    Gp=gram(w1,rgb,ell=2)
    w1*=np.clip(np.sqrt(np.diag(g["G1"])/np.maximum(np.diag(Gp),1e-12)),.65,2)[:,None,None,None]
    b1=Z["conv1_b"]-(2/3)*dc(w1,64).sum(1)
    w2=project(np.einsum("oihw,ij->ojhw",Z["conv2_w"],P1,optimize=True))
    Gp=gram(w2,g["C1"][np.ix_(i1,i1)])
    w2*=np.clip(np.sqrt(np.diag(g["G2"])/np.maximum(np.diag(Gp),1e-12)),.65,2)[:,None,None,None]
    mu2=dc(Z["conv2_w"],32)@g["m1"]+Z["conv2_b"]
    b2=mu2-dc(w2,32)@g["m1"][i1]
    wp,pp=poolkernel(Z["conv3_w"])
    w3=project(np.einsum("oihw,ij->ojhw",wp,P2,optimize=True),pos=pp)
    Gp=gram(w3,g["C2"][np.ix_(i2,i2)])
    w3*=np.clip(np.sqrt(np.diag(g["G3"])/np.maximum(np.diag(Gp),1e-12)),.65,2)[:,None,None,None]
    Gp=gram(w3,g["C2"][np.ix_(i2,i2)])
    mu3=g["m3"]-np.diag(Gp)/(2*np.pi*np.maximum(g["m3"],1e-6))
    b3=mu3-dc(w3,16)@g["m2"][i2]
    n=dict(c1_w=w1[i1],c1_b=b1[i1],c2_w=w2[i2],c2_b=b2[i2],c3_w=w3[i3],c3_b=b3[i3])
    e=dict(i1=i1,i2=i2,i3=i3,P1=P1,P2=P2,P3=P3,
           C3s=g["C3"][np.ix_(i3,i3)],m3s=g["m3"][i3])
    return n,e

def front_weight_losses(g,Q,e):
    losses=[]
    for l in range(1,4):
        C=g[f"C{l}"]; P=e[f"P{l}"]; ids=e[f"i{l}"]
        R=C-P@C[ids]-C[:,ids]@P.T+P@C[np.ix_(ids,ids)]@P.T
        losses.append(float(np.sum(Q[f"Q{l}"]*R)/np.sum(Q[f"Q{l}"]*C)))
    return np.array(losses)

def cross_gram(wa,wb,C,pa=None,pb=None,ell=1.5):
    if pa is None: pa=positions(*wa.shape[2:])
    if pb is None: pb=positions(*wb.shape[2:])
    return np.einsum("oik,ij,kl,pjl->op",
                     wa.reshape(wa.shape[0],wa.shape[1],-1),C,spatial(pa,pb,ell),
                     wb.reshape(wb.shape[0],wb.shape[1],-1),optimize=True)

def joint_rect(Gs,Gt,Gx,ss,st):
    ns=np.sqrt(np.maximum(np.diag(Gs),1e-12))
    nt=np.sqrt(np.maximum(np.diag(Gt),1e-12))
    r=np.clip(Gx/(ns[:,None]*nt[None,:]),-1,1)
    X=(.75*r+.25*r*r)*ss[:,None]*st[None,:]
    return covmetric(Gs,ss),covmetric(Gt,st),X

def target_subset(S,T,X,Q,k):
    Rt=T.copy(); Rx=X.copy(); chosen=[]
    for _ in range(k):
        d=np.maximum(np.diag(Rt),1e-12)
        gain=np.einsum("ij,ik,kj->j",Rx,Q,Rx,optimize=True)/d
        gain[chosen]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j)
        x=Rx[:,j].copy(); t=Rt[:,j].copy()
        Rx-=np.outer(x,t)/d[j]
        Rt-=np.outer(t,t)/d[j]
        Rt=(Rt+Rt.T)*.5
    ids=np.array(chosen)
    Tss=T[np.ix_(ids,ids)]
    P=X[:,ids]@np.linalg.pinv(Tss+.02*np.diag(np.maximum(np.diag(Tss),1e-12)),rcond=1e-10)
    return ids,P

def first_bank_metric(wtarget,mtarget,g):
    ws=Z["conv1_w"]; wt=wtarget
    os=positions(5,3)*2; ot=positions(3,3)*2
    allpos=np.vstack([(os[:,None,:]+positions(3,5)[None,:,:]).reshape(-1,2),
                      (ot[:,None,:]+positions(3,3)[None,:,:]).reshape(-1,2)])
    lower=allpos.min(0).astype(int); upper=allpos.max(0).astype(int)
    H,Wd=(upper-lower+1).astype(int)
    ns=len(ws)*len(os); nt=len(wt)*len(ot)
    E=np.zeros((ns+nt,3,H,Wd))
    start=0
    for bank,offsets in [(ws,os),(wt,ot)]:
        kh,kw=bank.shape[2:]
        for c in range(len(bank)):
            for j,(dy,dx) in enumerate(offsets.astype(int)):
                y=dy-kh//2-lower[0]; x=dx-kw//2-lower[1]
                E[start+c*len(offsets)+j,:,y:y+kh,x:x+kw]=bank[c]
        start+=len(bank)*len(offsets)
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    M=np.kron(rgb,spatial(positions(H,Wd),ell=2))
    E=E.reshape(ns+nt,-1)
    G=E@M@E.T
    scales=1.46*np.r_[np.repeat(g["m1"],len(os)),np.repeat(mtarget,len(ot))]
    C=covmetric(G,scales)
    return C[:ns,:ns],C[ns:,ns:],C[:ns,ns:]

def joint_front(g,Q):
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    w1=project(Z["conv1_w"],ell=2)
    Gs1=gram(Z["conv1_w"],rgb,ell=2)
    Gt1=gram(w1,rgb,ell=2)
    w1*=np.clip(np.sqrt(np.diag(Gs1)/np.maximum(np.diag(Gt1),1e-12)),.65,2)[:,None,None,None]
    Gt1=gram(w1,rgb,ell=2)
    Gx1=cross_gram(Z["conv1_w"],w1,rgb,ell=2)
    S1,T1,X1=joint_rect(Gs1,Gt1,Gx1,1.46*g["m1"],1.46*g["m1"])
    i1,P1=target_subset(S1,T1,X1,Q["Q1"],16)
    b1=Z["conv1_b"]-(2/3)*dc(w1,64).sum(1)
    n=dict(c1_w=w1[i1],c1_b=b1[i1])

    Css,Ctt,Cst=first_bank_metric(w1[i1],g["m1"][i1],g)
    Ws=Z["conv2_w"].reshape(64,-1)
    Gs2=Ws@Css@Ws.T
    Wt=Ws@Cst@np.linalg.pinv(Ctt+.02*np.diag(np.maximum(np.diag(Ctt),1e-12)),rcond=1e-10)
    Gt2=Wt@Ctt@Wt.T
    Wt*=np.clip(np.sqrt(np.diag(Gs2)/np.maximum(np.diag(Gt2),1e-12)),.65,2)[:,None]
    Gt2=Wt@Ctt@Wt.T; Gx2=Ws@Cst@Wt.T
    S2,T2,X2=joint_rect(Gs2,Gt2,Gx2,1.46*g["m2"],1.46*g["m2"])
    i2,P2=target_subset(S2,T2,X2,Q["Q2"],32)
    w2=Wt.reshape(64,16,3,3)
    mu2=dc(Z["conv2_w"],32)@g["m1"]+Z["conv2_b"]
    b2=mu2-dc(w2,32)@g["m1"][i1]
    n.update(c2_w=w2[i2],c2_b=b2[i2])
    T2s=T2[np.ix_(i2,i2)]; X2s=X2[:,i2]

    wp,pp=poolkernel(Z["conv3_w"])
    # Preserve the actual pooling footprint's half-cell displacement.
    pp=pp+.5
    wc=np.einsum("oihw,ij->ojhw",wp,P2,optimize=True)
    w3=project(wc,pos=pp,ell=1.5)
    Gs3=gram(wp,S2,ell=1.5,pos=pp)
    Gt3=gram(w3,T2s,ell=1.5)
    w3*=np.clip(np.sqrt(np.diag(Gs3)/np.maximum(np.diag(Gt3),1e-12)),.65,2)[:,None,None,None]
    Gt3=gram(w3,T2s,ell=1.5)
    Gx3=cross_gram(wp,w3,X2s,pa=pp,ell=1.5)
    S3,T3,X3=joint_rect(Gs3,Gt3,Gx3,g["m3"],g["m3"])
    i3,P3=target_subset(S3,T3,X3,Q["Q3"],48)
    mu3=g["m3"]-np.diag(Gt3)/(2*np.pi*np.maximum(g["m3"],1e-6))
    b3=mu3-dc(w3,16)@g["m2"][i2]
    n.update(c3_w=w3[i3],c3_b=b3[i3])
    e=dict(i1=i1,i2=i2,i3=i3,P1=P1,P2=P2,P3=P3,
           C3s=T3[np.ix_(i3,i3)],m3s=g["m3"][i3])
    return n,e

def actual_joint_front_losses(n,e,g,Q):
    rgb=np.full((3,3),.85)+np.eye(3)*.15
    gs=gram(Z["conv1_w"],rgb,ell=2)
    gt=gram(n["c1_w"],rgb,ell=2)
    gx=cross_gram(Z["conv1_w"],n["c1_w"],rgb,ell=2)
    S1,T1,X1=joint_rect(gs,gt,gx,1.46*g["m1"],1.46*g["m1"][e["i1"]])
    Css,Ctt,Cst=first_bank_metric(n["c1_w"],g["m1"][e["i1"]],g)
    ws=Z["conv2_w"].reshape(64,-1); wt=n["c2_w"].reshape(32,-1)
    S2,T2,X2=joint_rect(ws@Css@ws.T,wt@Ctt@wt.T,ws@Cst@wt.T,
                       1.46*g["m2"],1.46*g["m2"][e["i2"]])
    wp,pp=poolkernel(Z["conv3_w"]); pp+=.5
    gs=gram(wp,S2,pos=pp)
    gt=gram(n["c3_w"],T2)
    gx=cross_gram(wp,n["c3_w"],X2,pa=pp)
    S3,T3,X3=joint_rect(gs,gt,gx,g["m3"],g["m3"][e["i3"]])
    losses=[]
    for l,(S,T,X) in enumerate([(S1,T1,X1),(S2,T2,X2),(S3,T3,X3)],1):
        P=e[f"P{l}"]
        R=S-P@X.T-X@P.T+P@T@P.T
        losses.append(float(np.sum(Q[f"Q{l}"]*R)/np.sum(Q[f"Q{l}"]*S)))
    return np.array(losses)

def source_to_front(A,e):
    if "P3spatial" in e:
        return adjoint(A,e["P3spatial"])
    return map_channels(A,e["P3"])

def spatial_front_reconstruction(n,e,g,Q):
    Css,Ctt,Cst=first_bank_metric(n["c1_w"],g["m1"][e["i1"]],g)
    ws=Z["conv2_w"].reshape(64,-1); wt=n["c2_w"].reshape(32,-1)
    S2,T2,X2=joint_rect(ws@Css@ws.T,wt@Ctt@wt.T,ws@Cst@wt.T,
                       1.46*g["m2"],1.46*g["m2"][e["i2"]])
    wp,pp=poolkernel(Z["conv3_w"]); pp+=.5
    w3=n["c3_w"]; pt=positions(3,3)
    Gs=gram(wp,S2,pos=pp)
    offsets=positions(3,3)
    Gx=np.zeros((96,48,9))
    Gt=np.zeros((48,9,48,9))
    cache={}
    for j,off in enumerate(offsets):
        Gx[:,:,j]=cross_gram(wp,w3,X2,pa=pp,pb=pt+2*off)
    for j,offj in enumerate(offsets):
        for k,offk in enumerate(offsets):
            delta=tuple((2*(offk-offj)).astype(int))
            if delta not in cache:
                cache[delta]=cross_gram(w3,w3,T2,pa=pt,pb=pt+np.array(delta))
            Gt[:,j,:,k]=cache[delta]
    Gx=Gx.reshape(96,432); Gt=Gt.reshape(432,432)
    S,T,X=joint_rect(Gs,Gt,Gx,g["m3"],np.repeat(g["m3"][e["i3"]],9))
    P=X@np.linalg.pinv(T+.03*np.diag(np.maximum(np.diag(T),1e-12)),rcond=1e-10)
    Pold=np.zeros((96,48,9)); Pold[:,:,4]=e["P3"]; Pold=Pold.reshape(96,432)
    def loss(F):
        R=S-F@X.T-X@F.T+F@T@F.T
        return float(np.sum(Q["Q3"]*R)/np.sum(Q["Q3"]*S))
    oldloss=loss(Pold); newloss=loss(P)
    enew=dict(e)
    enew["P3spatial"]=P.reshape(96,48,3,3)
    enew["P3"]=dc(enew["P3spatial"],8)
    return enew,oldloss,newloss
