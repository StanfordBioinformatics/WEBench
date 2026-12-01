# WHY: Build a threshold-sensitive polynomial embedding of affine weight tensors,
# then solve only weight-space reconstruction problems for c1 and c2.
from pathlib import Path
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def threshold_geometry(G,ba,bb=None,va=None,vb=None):
    # Fixed polynomial feature map of affine filter coefficients.
    # Its coefficients depend on each filter's bias/norm ratio.
    # No individual input or network activation is involved.
    if bb is None: bb=ba
    if va is None: va=np.diag(G)
    if vb is None: vb=va
    sa=np.sqrt(np.maximum(va,1e-12)); sb=np.sqrt(np.maximum(vb,1e-12))
    def coeff(b,s):
        t=np.asarray(b)/s; ph=phi(t)
        cs=[s*ndtr(t)]
        hm2=np.ones_like(t); hm1=t.copy()
        import math
        for n in range(2,9):
            if n==2: h=hm2
            elif n==3: h=hm1
            else:
                h=t*hm1-(n-3)*hm2
                hm2,hm1=hm1,h
            cs.append(s*ph*((-1.)**(n-2))*h/np.sqrt(float(math.factorial(n))))
        mean=normal_mean(b,s)
        var=np.maximum((s*s+b*b)*ndtr(t)+b*s*ph-mean*mean,0)
        remainder=np.maximum(var-sum(c*c for c in cs),0)
        return cs,np.sqrt(remainder)
    ca,ra=coeff(np.asarray(ba),sa); cb,rb=coeff(np.asarray(bb),sb)
    rho=np.clip(G/(sa[:,None]*sb[None,:]),-1,1)
    K=np.zeros_like(G)
    for n,(a,b) in enumerate(zip(ca,cb),1):
        K+=a[:,None]*b[None,:]*rho**n
    K+=ra[:,None]*rb[None,:]*rho**10
    return K

def outgoing_metric(w):
    Q=np.einsum("oihw,ojhw->ij",w,w)
    return .9*Q+.1*np.diag(np.diag(Q))

def representatives_q(Kss,Ksc,Kcc,k,Q=None,ridge=.005):
    if Q is None: Q=np.eye(len(Kss))
    Q=Q/np.maximum(np.trace(Q)/len(Q),1e-20)
    chosen=[]; available=np.ones(len(Kcc),bool)
    reg=ridge*np.maximum(np.diag(Kcc),np.mean(np.diag(Kcc))*.05)
    for it in range(k):
        if chosen:
            M=Kcc[np.ix_(chosen,chosen)]+np.diag(reg[chosen])
            R=Ksc-Ksc[:,chosen]@np.linalg.solve(M,Kcc[chosen,:])
            den=np.diag(Kcc)+reg-np.sum(Kcc[:,chosen]*np.linalg.solve(M,Kcc[chosen,:]).T,axis=1)
        else:
            R=Ksc; den=np.diag(Kcc)+reg
        gain=np.sum(R*(Q@R),axis=0)/np.maximum(den,1e-12)
        gain[~available]=-np.inf
        j=int(np.argmax(gain)); chosen.append(j); available[j]=False
    M=Kcc[np.ix_(chosen,chosen)]+np.diag(reg[chosen])
    D=np.linalg.solve(M,Ksc[:,chosen].T).T
    residual=Kss-D@Ksc[:,chosen].T-Ksc[:,chosen]@D.T+D@Kcc[np.ix_(chosen,chosen)]@D.T
    err=float(np.sum(Q*residual)/max(np.sum(Q*Kss),1e-20))
    return np.array(chosen),D,err

def patch_cross(wa,pa,wb,pb,mode="ordinary"):
    na,nb=len(wa),len(wb)
    ha,xa=wa.shape[-2:]; hb,xb=wb.shape[-2:]
    ca=np.array([(c,y-ha//2,x-xa//2) for c in range(3) for y in range(ha) for x in range(xa)])
    cb=np.array([(c,y-hb//2,x-xb//2) for c in range(3) for y in range(hb) for x in range(xb)])
    fa=wa.reshape(na,-1); fb=wb.reshape(nb,-1)
    slopes=1+.5*GEO["mu"]
    out=np.empty((na,len(pa),nb,len(pb)))
    cache={}
    for i,(ay,ax) in enumerate(pa):
        for j,(by,bx) in enumerate(pb):
            d=(2*(by-ay),2*(bx-ax))
            if d not in cache:
                cbb=cb.copy(); cbb[:,1]+=d[0]; cbb[:,2]+=d[1]
                C=photo_cov(ca,cbb)
                if mode=="dark":
                    C=slopes[ca[:,0].astype(int),None]*slopes[None,cbb[:,0].astype(int)]*C+.125*C*C
                elif mode=="mixed":
                    C=slopes[ca[:,0].astype(int),None]*C
                cache[d]=fa@C@fb.T
            out[:,i,:,j]=cache[d]
    return out.reshape(na*len(pa),nb*len(pb))

def first_two_refined():
    mu=GEO["mu"]; C=GEO["covariance"]; w=Z["conv1_w"]; b=Z["conv1_b"]
    dc=w.sum((2,3)); var=np.diag(C).reshape(3,15)[:,0]
    slope=1+.5*mu; shift=-1+.25*(var-mu*mu)
    mud=slope*mu+shift
    inds=np.array([c*15+y*5+x for c in range(3) for y in range(3) for x in range(1,4)])
    Cs=C[np.ix_(inds,inds)]
    Wg=(w*slope[None,:,None,None]).reshape(32,-1)
    wp=Wg@C[:,inds]@np.linalg.inv(Cs+1e-6*np.eye(27))
    beta=b+dc@mud
    bp=beta-wp@np.repeat(mu,9)
    wpc=wp.reshape(32,3,3,3)
    zero=np.array([[0,0]])
    gs=patch_cross(w,zero,w,zero,"dark")
    gn=patch_cross(w,zero,w,zero)
    gc=patch_cross(wpc,zero,wpc,zero)
    gx=patch_cross(w,zero,wpc,zero,"mixed")
    Kss=threshold_geometry(gs,beta)
    Kcc=threshold_geometry(gc,beta)
    Ksc=threshold_geometry(gx,beta,beta,np.diag(gs),np.diag(gc))
    sel1,D1,err1=representatives_q(Kss,Ksc,Kcc,16,outgoing_metric(Z["conv2_w"]))
    w1=wpc[sel1]; b1=bp[sel1]
    betan=GEO["beta1"]
    m1=np.maximum(.005,CENT["m1"]+normal_mean(beta,np.sqrt(np.diag(gs)))-normal_mean(betan,np.sqrt(np.diag(gn))))
    mc=np.maximum(.005,m1+normal_mean(beta,np.sqrt(np.diag(gc)))-normal_mean(beta,np.sqrt(np.diag(gs))))
    m1s=mc[sel1]
    ps=np.array([(y,x) for y in range(-2,3) for x in range(-1,2)])
    pc=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    Gss=patch_cross(w,ps,w,ps,"dark")
    Gnn=patch_cross(w,ps,w,ps)
    Gcc=patch_cross(w1,pc,w1,pc)
    Gsc=patch_cross(w,ps,w1,pc,"mixed")
    vs=np.repeat(np.diag(gs),len(ps)); vn=np.repeat(np.diag(gn),len(ps))
    vc=np.repeat(np.diag(gc)[sel1],len(pc))
    Ks=threshold_geometry(Gss,np.repeat(beta,len(ps)),va=vs)
    Kn=threshold_geometry(Gnn,np.repeat(betan,len(ps)),va=vn)
    Kc=threshold_geometry(Gcc,np.repeat(beta[sel1],len(pc)),va=vc)
    Kx=threshold_geometry(Gsc,np.repeat(beta,len(ps)),np.repeat(beta[sel1],len(pc)),vs,vc)
    W2=Z["conv2_w"].reshape(64,-1)
    reg=.008*np.maximum(np.diag(Kc),np.mean(np.diag(Kc))*.05)
    wp2=W2@Kx@np.linalg.inv(Kc+np.diag(reg))
    g2s=W2@Ks@W2.T; g2n=W2@Kn@W2.T
    g2p=wp2@Kc@wp2.T
    # Partial norm restoration, fixed in advance as a square-root correction.
    gain=np.clip(np.sqrt(np.maximum(np.diag(g2s),1e-10)/np.maximum(np.diag(g2p),1e-10)),.8,1.6)**.5
    wp2*=gain[:,None]
    g2p=wp2@Kc@wp2.T; g2x=W2@Kx@wp2.T
    beta2=Z["conv2_b"]+Z["conv2_w"].sum((2,3))@m1
    bp2=beta2-wp2.reshape(64,16,3,3).sum((2,3))@m1s
    K2s=threshold_geometry(g2s,beta2); K2p=threshold_geometry(g2p,beta2)
    K2x=threshold_geometry(g2x,beta2,beta2,np.diag(g2s),np.diag(g2p))
    K2n=threshold_geometry(g2n,CENT["beta2"])
    sel2,D2,err2=representatives_q(K2s,K2x,K2p,32,outgoing_metric(Z["conv3_w"]))
    wc2=wp2[sel2].reshape(32,16,3,3); bc2=bp2[sel2]
    m2=np.maximum(.005,CENT["m2"]+normal_mean(beta2,np.sqrt(np.diag(g2s)))-normal_mean(CENT["beta2"],np.sqrt(np.diag(g2n))))
    m2p=np.maximum(.005,m2+normal_mean(beta2,np.sqrt(np.diag(g2p)))-normal_mean(beta2,np.sqrt(np.diag(g2s))))
    m2s=m2p[sel2]
    C2=K2p[np.ix_(sel2,sel2)]
    C2sc=K2x[:,sel2]
    # Estimate a stationary spatial length by contracting shifted weight tensors.
    spatial=[]
    wf=wc2.reshape(32,-1)
    gp0=g2p[np.ix_(sel2,sel2)]
    for dy,dx in [(1,0),(0,1),(1,1),(2,0),(0,2)]:
        other=pc+np.array([2*dy,2*dx])
        g1cross=patch_cross(w1,pc,w1,other)
        k1cross=threshold_geometry(g1cross,np.repeat(beta[sel1],len(pc)),np.repeat(beta[sel1],len(pc)),vc,vc)
        cross=wf@k1cross@wf.T
        K=threshold_geometry(cross,beta2[sel2],beta2[sel2],np.diag(gp0),np.diag(gp0))
        rho=float(np.mean(np.diag(K)/np.maximum(np.diag(C2),1e-12)))
        spatial.append((float(np.hypot(dy,dx)),rho))
    ell=float(np.clip(np.median([d/-np.log(np.clip(r,.08,.95)) for d,r in spatial]),.5,5))
    print("c1 representatives",sel1.tolist(),"weighted tensor error",round(err1,4))
    print("c2 representatives",sel2.tolist(),"weighted tensor error",round(err2,4))
    print("spatial metric",spatial,"length",round(ell,3))
    print("source c2 weight-metric scales natural/dark:",
          np.round(np.quantile(np.sqrt(np.diag(g2n)),[0,.25,.5,.75,1]),3),
          np.round(np.quantile(np.sqrt(np.diag(g2s)),[0,.25,.5,.75,1]),3))
    print("normalization scales from biases:",np.round(np.quantile(scale_from_center(CENT["m2"],CENT["beta2"]),[0,.25,.5,.75,1]),3))
    np.savez("/work/early_blocks.npz",c1_w=w1,c1_b=b1,c2_w=wc2,c2_b=bc2,
             D1=D1,D2=D2,m1=m1,m1s=m1s,m2=m2,m2s=m2s,
             C2=C2,C2source=K2s,C2cross=C2sc,C2natural=K2n,ell2=ell,
             sel1=sel1,sel2=sel2)
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.first_two_refined()
