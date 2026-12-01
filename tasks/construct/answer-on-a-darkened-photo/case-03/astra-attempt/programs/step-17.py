# WHY: Expand the specified square algebraically in weight space and reconstruct
# its linear/quadratic filter tensors with a fixed pool of rectified affine filters.
# No examples, outputs, or activations are generated.
from pathlib import Path
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def composed_pack(w,beta,dark=False):
    n=len(w); kh,kw=w.shape[-2:]
    coords=np.array([(c,y-kh//2,x-kw//2) for c in range(3) for y in range(kh) for x in range(kw)])
    C=photo_cov(coords,coords)
    base=w.reshape(n,-1)
    if dark:
        slope=(1+.5*GEO["mu"])[coords[:,0].astype(int)]
        L=base*slope[None,:]; Q=.25*base
    else:
        L=base; Q=np.zeros_like(base)
    CL=L@C
    vlin=np.einsum("ni,ni->n",CL,L)
    vquad=2*np.einsum("ni,ij,nj->n",Q,C*C,Q,optimize=True)
    sigma=np.sqrt(np.maximum(vlin+vquad,1e-12))
    t=beta/sigma; ph=phi(t); gate=ndtr(t); second=ph/(2*sigma)
    U=gate[:,None]*L+4*second[:,None]*(Q*CL)
    import math
    coeff=[]
    h0=np.ones(n); h1=t.copy()
    for degree in range(1,9):
        if degree==1: c=sigma*gate
        else:
            if degree==2: h=h0
            elif degree==3: h=h1
            else:
                h=t*h1-(degree-3)*h0
                h0,h1=h1,h
            c=sigma*ph*((-1.)**(degree-2))*h/np.sqrt(float(math.factorial(degree)))
        coeff.append(c)
    mean=normal_mean(beta,sigma)
    normalvar=np.maximum((sigma*sigma+beta*beta)*ndtr(t)+beta*sigma*ph-mean*mean,0)
    rem=np.sqrt(np.maximum(normalvar-sum(c*c for c in coeff),0))
    # First-order non-Gaussian centering correction for the quadratic term.
    aBa=np.sum(Q*CL*CL,axis=1)
    correction=-t*ph*aBa/(sigma*sigma)
    mean=mean+np.clip(correction,-.2*sigma,.2*sigma)
    return dict(coords=coords,L=L,Q=Q,U=U,p=gate,d=second,s=sigma,
                coeff=coeff,rem=rem,mean=mean,beta=beta)

def composed_pair(A,B,C):
    L=A["L"]@C@B["L"].T
    out=A["U"]@C@B["U"].T
    qa=A["Q"]; qb=B["Q"]
    pa=A["p"]; pb=B["p"]; da=A["d"]; db=B["d"]
    if np.any(qa) and np.any(qb):
        out+=2*pa[:,None]*pb[None,:]*(qa@(C*C)@qb.T)
    if np.any(qa):
        x=qa@((C@B["L"].T)**2)
        out+=2*pa[:,None]*db[None,:]*x
    if np.any(qb):
        x=((A["L"]@C)**2)@qb.T
        out+=2*da[:,None]*pb[None,:]*x
    out+=2*da[:,None]*db[None,:]*L*L
    denom=A["s"][:,None]*B["s"][None,:]
    rho=np.clip(L/np.maximum(denom,1e-12),-1,1)
    for degree in range(3,9):
        out+=A["coeff"][degree-1][:,None]*B["coeff"][degree-1][None,:]*rho**degree
    out+=A["rem"][:,None]*B["rem"][None,:]*rho**10
    return out

def composed_patch(A,pa,B,pb):
    na=len(A["L"]); nb=len(B["L"])
    out=np.empty((na,len(pa),nb,len(pb))); cache={}
    for i,a in enumerate(pa):
        for j,b in enumerate(pb):
            delta=tuple(2*(np.asarray(b)-np.asarray(a)))
            if delta not in cache:
                cb=B["coords"].copy(); cb[:,1]+=delta[0]; cb[:,2]+=delta[1]
                cache[delta]=composed_pair(A,B,photo_cov(A["coords"],cb))
            out[:,i,:,j]=cache[delta]
    return out.reshape(na*len(pa),nb*len(pb))

def first_two_composed():
    mu=GEO["mu"]; C=GEO["covariance"]; w=Z["conv1_w"]; b=Z["conv1_b"]
    var=np.diag(C).reshape(3,15)[:,0]; slope=1+.5*mu
    shift=-1+.25*(var-mu*mu); mud=slope*mu+shift
    beta=b+padded_dc(w,64,32,2,(1,2))@mud
    natural=composed_pack(w,GEO["beta1"],False)
    target=composed_pack(w,beta,True)
    indices=np.array([c*15+y*5+x for c in range(3) for y in range(3) for x in range(1,4)])
    Cs=C[np.ix_(indices,indices)]
    L=(w*slope[None,:,None,None]).reshape(32,-1)
    cropped=L@C[:,indices]@np.linalg.inv(Cs+1e-6*np.eye(27))
    # Additional candidate direction: projection onto local RGB averages.
    avg=np.zeros((3,27))
    for c in range(3): avg[c,c*9:(c+1)*9]=1/9
    covavg=avg@Cs@avg.T
    color=L@C[:,indices]@avg.T@np.linalg.inv(covavg+1e-6*np.eye(3))@avg
    pool=[]; betas=[]; origin=[]
    for base in [cropped,color]:
        std=np.sqrt(np.maximum(np.einsum("ni,ij,nj->n",base,Cs,base,optimize=True),1e-12))
        for factor in [0.,-.8,.8]:
            pool.extend(base); betas.extend(beta+factor*std); origin.extend(range(32))
    # Declared intensity hinge bank; these are filter designs, not example inputs.
    for direction in [avg[0],avg[1],avg[2],avg.mean(0)]:
        for bias in [-1.25,0.,1.25,2.]:
            pool.append(direction.copy())
            betas.append(float(direction@np.repeat(mu,9)+bias))
            origin.append(-1)
    wp=np.asarray(pool); bc=np.asarray(betas); origin=np.asarray(origin)
    cw=wp.reshape(-1,3,3,3)
    cb=bc-padded_dc(cw,64,32,2,(1,1))@mu
    candidate=composed_pack(cw,bc,False)
    zero=np.array([[0,0]])
    Kss=composed_patch(target,zero,target,zero)
    Kcc=composed_patch(candidate,zero,candidate,zero)
    Ksc=composed_patch(target,zero,candidate,zero)
    sel1,D1,err1=representatives_q(Kss,Ksc,Kcc,16,outgoing_metric(Z["conv2_w"]))
    w1=cw[sel1]; b1=cb[sel1]; beta1=bc[sel1]
    selected=composed_pack(w1,beta1,False)
    calibration=CENT["m1"]-natural["mean"]
    m1=np.maximum(.005,target["mean"]+calibration)
    m1s=selected["mean"].copy()
    for j,idx in enumerate(sel1):
        orig=origin[idx]
        if orig>=0:
            ratio=selected["s"][j]/natural["s"][orig]
            tnew=beta1[j]/selected["s"][j]
            told=GEO["beta1"][orig]/natural["s"][orig]
            m1s[j]+=calibration[orig]*np.clip(ratio*phi(tnew)/max(phi(told),.05),0,1.5)
    m1s=np.maximum(.005,m1s)
    ps=np.array([(y,x) for y in range(-2,3) for x in range(-1,2)])
    pc=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    Ks=composed_patch(target,ps,target,ps)
    Kn=composed_patch(natural,ps,natural,ps)
    Kc=composed_patch(selected,pc,selected,pc)
    Kx=composed_patch(target,ps,selected,pc)
    W2=Z["conv2_w"].reshape(64,-1)
    reg=.008*np.maximum(np.diag(Kc),np.mean(np.diag(Kc))*.05)
    wp2=W2@Kx@np.linalg.inv(Kc+np.diag(reg))
    g2s=W2@Ks@W2.T; g2n=W2@Kn@W2.T; g2p=wp2@Kc@wp2.T
    gain=np.clip(np.sqrt(np.maximum(np.diag(g2s),1e-10)/np.maximum(np.diag(g2p),1e-10)),.8,1.6)**.5
    wp2*=gain[:,None]
    g2p=wp2@Kc@wp2.T; g2x=W2@Kx@wp2.T
    beta2=Z["conv2_b"]+CENT["dc2"]@m1
    bp2=beta2-padded_dc(wp2.reshape(64,16,3,3),32,16,2,(1,1))@m1s
    K2s=threshold_geometry(g2s,beta2); K2p=threshold_geometry(g2p,beta2)
    K2x=threshold_geometry(g2x,beta2,beta2,np.diag(g2s),np.diag(g2p))
    K2n=threshold_geometry(g2n,CENT["beta2"])
    sel2,D2,err2=representatives_q(K2s,K2x,K2p,32,outgoing_metric(Z["conv3_w"]))
    wc2=wp2[sel2].reshape(32,16,3,3); bc2=bp2[sel2]
    m2=np.maximum(.005,CENT["m2"]+normal_mean(beta2,np.sqrt(np.diag(g2s)))-normal_mean(CENT["beta2"],np.sqrt(np.diag(g2n))))
    m2p=np.maximum(.005,m2+normal_mean(beta2,np.sqrt(np.diag(g2p)))-normal_mean(beta2,np.sqrt(np.diag(g2s))))
    m2s=m2p[sel2]; C2=K2p[np.ix_(sel2,sel2)]
    wf=wc2.reshape(32,-1); gp0=g2p[np.ix_(sel2,sel2)]
    spatial=[]
    for dy,dx in [(1,0),(0,1),(1,1),(2,0),(0,2)]:
        K=composed_patch(selected,pc,selected,pc+np.array([2*dy,2*dx]))
        G=wf@K@wf.T
        P=threshold_geometry(G,beta2[sel2],beta2[sel2],np.diag(gp0),np.diag(gp0))
        rho=float(np.mean(np.diag(P)/np.maximum(np.diag(C2),1e-12)))
        spatial.append((float(np.hypot(dy,dx)),rho))
    ell=float(np.clip(np.median([d/-np.log(np.clip(r,.08,.95)) for d,r in spatial]),.5,5))
    print("c1 candidate bank",len(cw),"selected",sel1.tolist(),"source directions",origin[sel1].tolist())
    print("composition-aware tensor errors c1/c2",round(err1,4),round(err2,4))
    print("source c1 kernel minimum eigenvalue",round(float(np.linalg.eigvalsh(Kss).min()),9))
    print("second-layer spatial length",round(ell,3))
    np.savez("/work/early_blocks.npz",c1_w=w1,c1_b=b1,c2_w=wc2,c2_b=bc2,
             D1=D1,D2=D2,m1=m1,m1s=m1s,m2=m2,m2s=m2s,
             C2=C2,C2source=K2s,C2cross=K2x[:,sel2],C2natural=K2n,ell2=ell,
             sel1=sel1,sel2=sel2)
''')
import shutil
shutil.copyfile("/work/answer.npz","/work/affine_design.npz")
import sys
sys.path.insert(0,"/work")
import construct
construct.first_two_composed()
construct.third_block()
construct.third_spatial_decoder()
construct.late_statistics()
construct.bottleneck_and_head()
construct.dense_head_geometry()
construct.write_answer()
