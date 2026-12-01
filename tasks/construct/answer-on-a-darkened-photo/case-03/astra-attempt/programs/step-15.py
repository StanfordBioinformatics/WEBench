# WHY: Derive late-block affine coefficients and a task-weighted channel bottleneck,
# using only weight contractions, bias equations, and declared analytic approximations.
from pathlib import Path
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def axis_cov(pa,pb,ells):
    pa=np.asarray(pa); pb=np.asarray(pb)
    d=(pa[:,None]-pb[None,:])/np.asarray(ells)[None,None,:]
    return np.exp(-np.sqrt(np.sum(d*d,axis=2)))

def infer_lengths(w,C,coords,ells,beta,scale=None):
    G=tensor_gram(w,C,axis_cov(coords,coords,ells))
    if scale is None: scale=np.ones(len(w))
    v=np.diag(G)*scale*scale
    K0=threshold_geometry(G*scale[:,None]*scale[None,:],beta)
    out=[]
    for axis in range(2):
        estimates=[]
        for step in [1,2]:
            d=np.zeros(2); d[axis]=step
            X=tensor_gram(w,C,axis_cov(coords,coords+d,ells))
            X=X*scale[:,None]*scale[None,:]
            K=threshold_geometry(X,beta,beta,v,v)
            rho=float(np.sum(np.diag(K))/max(np.trace(K0),1e-12))
            estimates.append(step/-np.log(np.clip(rho,.05,.95)))
        out.append(float(np.clip(np.mean(estimates),.5,5)))
    return np.array(out)

def adjoint_weight_conv(A,W):
    # Contract head coefficient tensors with a convolution's coefficients.
    # A is a collection of weight tensors, never an activation tensor.
    n,oc,H,L=A.shape; ic=W.shape[1]; kh,kw=W.shape[-2:]
    B=np.zeros((n,ic,H,L))
    for ky in range(kh):
        dy=ky-kh//2
        yo=slice(max(0,-dy),min(H,H-dy)); yi=slice(max(0,dy),min(H,H+dy))
        for kx in range(kw):
            dx=kx-kw//2
            xo=slice(max(0,-dx),min(L,L-dx)); xi=slice(max(0,dx),min(L,L+dx))
            B[:,:,yi,xi]+=np.einsum("noyx,oi->niyx",A[:,:,yo,xo],W[:,:,ky,kx],optimize=True)
    return B

def late_statistics():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    pa=np.array([(y,x) for y in range(-2,4) for x in range(-2,4)])
    Wa=M["source_proxy"]; ell2=float(E["ell2"])
    g3n=tensor_gram(Wa,E["C2natural"],spatial_cov(pa,pa,ell2))
    b3n=bias_from_center(CENT["m3"],np.sqrt(np.diag(g3n)))
    C3n=threshold_geometry(g3n,b3n); C3d=M["C3source"]
    lengths3=infer_lengths(Wa,E["C2natural"],pa,[ell2,ell2],b3n)/2
    lengths3=np.clip(lengths3,.5,4)
    W4,_,_,_=residual_weights(); F4=W4.reshape(96,96,9)
    coords4=np.array([(y,x) for y in [-1,0,1] for x in [-1,0,1]])
    R4=axis_cov(coords4,coords4,lengths3)
    g4n=tensor_gram(F4,C3n,R4); g4d=tensor_gram(F4,C3d,R4)
    b4n=CENT["m3"]+CENT["beta4"]
    b4d=M["m3"]+Z["conv4_b"]+CENT["dc4"]@M["m3"]
    sig4n=np.clip(scale_from_center(CENT["m4"],b4n),.45,1.8)
    cal4=sig4n/np.sqrt(np.maximum(np.diag(g4n),1e-12))
    g4n*=cal4[:,None]*cal4[None,:]; g4d*=cal4[:,None]*cal4[None,:]
    sig4d=np.sqrt(np.maximum(np.diag(g4d),1e-12))
    m4d=np.maximum(.01,CENT["m4"]+normal_mean(b4d,sig4d)-normal_mean(b4n,sig4n))
    p4=np.clip(ndtr(b4d/sig4d),.15,.98); k4=m4d-p4*b4d
    C4n=threshold_geometry(g4n,b4n); C4d=threshold_geometry(g4d,b4d)
    lengths4=infer_lengths(F4,C3n,coords4,lengths3,b4n,cal4)
    W5=Z["conv5_w"].reshape(128,96,7)
    coords5=np.array([(0,x) for x in range(-3,4)])
    R5=axis_cov(coords5,coords5,lengths4)
    g5n=tensor_gram(W5,C4n,R5); g5d=tensor_gram(W5,C4d,R5)
    b5n=CENT["beta5"]; b5d=Z["conv5_b"]+CENT["dc5"]@m4d
    sig5n=scale_from_center(CENT["m5"],b5n)
    cal5=sig5n/np.sqrt(np.maximum(np.diag(g5n),1e-12))
    g5n*=cal5[:,None]*cal5[None,:]; g5d*=cal5[:,None]*cal5[None,:]
    sig5d=np.sqrt(np.maximum(np.diag(g5d),1e-12))
    m5d=normal_mean(b5d,sig5d); p5=ndtr(b5d/sig5d); k5=m5d-p5*b5d
    C5n=threshold_geometry(g5n,b5n); C5d=threshold_geometry(g5d,b5d)
    lengths5=infer_lengths(W5,C4n,coords5,lengths4,b5n,cal5)
    W6=Z["conv6_w"].reshape(128,128,7)
    coords6=np.array([(y,0) for y in range(-3,4)])
    R6=axis_cov(coords6,coords6,lengths5)
    g6n=tensor_gram(W6,C5n,R6); g6d=tensor_gram(W6,C5d,R6)
    b6n=CENT["beta6"]; b6d=Z["conv6_b"]+CENT["dc6"]@m5d
    raw6=np.sqrt(np.maximum(np.diag(g6n),1e-12))
    # No following BN encodes the final scale; use the preceding BN scale
    # with shrunk, weight-derived channel differences.
    sig6n=np.median(sig5n)*np.clip(raw6/np.median(raw6),.5,2.)**.5
    cal6=sig6n/raw6
    g6n*=cal6[:,None]*cal6[None,:]; g6d*=cal6[:,None]*cal6[None,:]
    sig6d=np.sqrt(np.maximum(np.diag(g6d),1e-12))
    m6d=normal_mean(b6d,sig6d); p6=ndtr(b6d/sig6d); k6=m6d-p6*b6d
    C6d=threshold_geometry(g6d,b6d)
    lengths6=infer_lengths(W6,C5n,coords6,lengths5,b6n,cal6)
    grid=np.array([(y,x) for y in range(8) for x in range(8)])
    spatial=axis_cov(grid,grid,lengths6)
    rbar=float(spatial.mean()); neff=max(2.,1/rbar)
    within=(1-rbar)*C6d
    q=Z["attn_q"]
    scorevar=float(q@within@q)
    tilt=(1-1/neff)/np.sqrt(1+max(scorevar,0)/(2*np.log(neff)))
    attention_offset=tilt*(within@q)
    head_center=Z["fc1_b"]+Z["fc1_w"]@(m6d+attention_offset)
    pooled_cov=(rbar+.25*(1-rbar))*C6d
    head_cov=Z["fc1_w"]@pooled_cov@Z["fc1_w"].T
    head_slope=ndtr(head_center/np.sqrt(np.maximum(np.diag(head_cov),1e-12)))
    print("late spatial lengths",np.round(np.r_[lengths3,lengths4,lengths5,lengths6],3))
    print("late slope medians",np.round([np.median(p4),np.median(p5),np.median(p6)],3))
    print("late normalization centers (medians)",np.round([np.median(m4d),np.median(m5d),np.median(m6d)],3))
    print("attention approximation: effective positions",round(neff,3),"score variance",round(scorevar,3),
          "offset norm",round(float(np.linalg.norm(attention_offset)),3))
    np.savez("/work/late_statistics.npz",p4=p4,k4=k4,p5=p5,k5=k5,p6=p6,k6=k6,
             m4=m4d,m5=m5d,m6=m6d,beta5=b5d,sigma5=sig5d,
             C6=C6d,attention_offset=attention_offset,head_center=head_center,head_slope=head_slope,
             lengths3=lengths3,lengths4=lengths4,lengths5=lengths5,lengths6=lengths6)

def bottleneck_and_head():
    E=np.load("/work/early_blocks.npz"); M=np.load("/work/middle_block.npz")
    S=np.load("/work/middle_spatial_decoder.npz"); LATE=np.load("/work/late_statistics.npz")
    D3=S["D3sp"]; W4,_,_,_=residual_weights()
    p4=LATE["p4"]; p5=LATE["p5"]; p6=LATE["p6"]
    A=np.broadcast_to(Z["fc1_w"][:,:,None,None]/64,(128,128,8,8)).copy()
    A=adjoint_weight_conv(A*p6[None,:,None,None],Z["conv6_w"])
    A=adjoint_weight_conv(A*p5[None,:,None,None],Z["conv5_w"])
    A=adjoint_weight_conv(A*p4[None,:,None,None],W4)
    A=adjoint_weight_conv(A,D3)
    C3=M["C3"]; m3=M["m3s"]
    S4=W4.sum((2,3))
    B5=Z["conv5_w"].sum((2,3))@(p4[:,None]*S4)@D3.sum((2,3))
    rawvar=np.einsum("ni,ij,nj->n",B5,C3,B5,optimize=True)
    gain=np.clip(LATE["sigma5"]/np.sqrt(np.maximum(rawvar,1e-12)),.25,4.)
    B5*=gain[:,None]
    var5=np.einsum("ni,ij,nj->n",B5,C3,B5,optimize=True)
    beta5=LATE["beta5"]
    pc=ndtr(beta5/np.sqrt(np.maximum(var5,1e-12)))
    C4all=threshold_geometry(B5@C3@B5.T,beta5)
    linear_fraction=pc*pc*var5/np.maximum(np.diag(C4all),1e-12)
    vals,vec=np.linalg.eigh(C3)
    sqrtC=vec*np.sqrt(np.maximum(vals,1e-8))[None,:]
    Aw=np.einsum("hip,ij->hjp",A.reshape(128,48,64),sqrtC,optimize=True)
    F2=Z["fc2_w"]-Z["fc2_w"].mean(0,keepdims=True)
    ph=LATE["head_slope"]
    U=(F2*ph[None,:])@Aw.reshape(128,-1)
    U=U.reshape(10,48,64)
    grid=np.array([(y,x) for y in range(8) for x in range(8)])
    R=spatial_cov(grid,grid,float(M["ell3"]))
    task=np.einsum("hip,pq,hjq->ij",U,R,U,optimize=True)
    importance=np.sum(F2*F2,axis=0)
    task+=.1*np.einsum("hip,pq,hjq,h->ij",Aw,R,Aw,importance,optimize=True)
    task=(task+task.T)/2
    V=B5@sqrtC
    basis=np.zeros((48,0)); chosen=[]
    for _ in range(16):
        residual=V-(V@basis)@basis.T
        norms=np.sum(residual*residual,axis=1)
        score=np.sum((residual@task)*residual,axis=1)/np.maximum(norms,1e-12)
        score*=np.clip(linear_fraction,0,1)**.25
        score[chosen]=-np.inf
        j=int(np.argmax(score)); chosen.append(j)
        u=residual[j]/np.sqrt(max(norms[j],1e-12))
        basis=np.column_stack([basis,u])
    chosen=np.array(chosen)
    B=B5[chosen]; beta=beta5[chosen]; P=pc[chosen]
    deriv=P[:,None]*B
    mat=deriv@C3@deriv.T
    reg=.008*np.maximum(np.diag(mat),np.mean(np.diag(mat))*.05)
    J=C3@deriv.T@np.linalg.inv(mat+np.diag(reg))
    Whead=np.einsum("hip,ij->hjp",A.reshape(128,48,64),J,optimize=True)
    mc=normal_mean(beta,np.sqrt(np.maximum(var5[chosen],1e-12)))
    b4=beta-B@m3
    bh=LATE["head_center"]-Whead.sum(2)@mc
    eig=np.linalg.eigvalsh(task)[::-1]
    retained=float(np.trace(basis.T@task@basis)/np.trace(task))
    print("c4 selected source-5 directions",chosen.tolist())
    print("task-weight linear subspace retained",round(retained,4),
          "rank-16 upper bound",round(float(eig[:16].sum()/eig.sum()),4))
    print("c4 gain quantiles",np.round(np.quantile(gain,[0,.25,.5,.75,1]),3))
    np.savez("/work/head_uncompressed.npz",c4_w=B[:,:,None,None],c4_b=b4,
             f1_w=Whead.reshape(128,1024),f1_b=bh,c4_center=mc,c4_beta=beta,
             c4_variance=var5[chosen],source5_selection=chosen,
             full_head_operator=A,decoder=J)
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.late_statistics()
construct.bottleneck_and_head()
