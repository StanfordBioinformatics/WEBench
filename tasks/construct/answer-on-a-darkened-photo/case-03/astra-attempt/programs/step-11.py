# WHY: Construct the third block through spatial/channel weight projections,
# and derive affine coefficients for the removed residual block.
from pathlib import Path
p=Path("/work/construct.py")
p.write_text(p.read_text()+r'''

def spatial_cov(pa,pb,ell):
    pa=np.asarray(pa); pb=np.asarray(pb)
    return np.exp(-np.sqrt(np.sum((pa[:,None]-pb[None,:])**2,axis=2))/ell)

def tensor_gram(A,C,R,B=None):
    if B is None: B=A
    T=np.einsum("aip,ij->ajp",A,C,optimize=True)
    T=np.einsum("ajp,pq->ajq",T,R,optimize=True)
    return T.reshape(len(A),-1)@B.reshape(len(B),-1).T

def residual_weights():
    W=np.zeros((96,96,3,3))
    for g in range(4):
        W[g*24:(g+1)*24,g*24:(g+1)*24]=Z["conv4_w"][g*24:(g+1)*24]
    W[np.arange(96),np.arange(96),1,1]+=1
    center4=CENT["m3"]+CENT["beta4"]
    sig4=np.clip(scale_from_center(CENT["m4"],center4),.45,1.6)
    p4=np.clip(ndtr(center4/sig4),.5,.9)
    k4=CENT["m4"]-p4*center4
    return W,p4,k4,sig4

def late_fused_kernel():
    W4,p4,k4,s4=residual_weights()
    W4a=W4*p4[:,None,None,None]
    W5=Z["conv5_w"]
    K=np.zeros((128,96,3,9))
    for y in range(3):
        for x in range(3):
            for t in range(7):
                K[:,:,y,x+t]+=W5[:,:,0,t]@W4a[:,:,y,x]
    return K

def third_block():
    E=np.load("/work/early_blocks.npz")
    ell=float(E["ell2"])
    Csrc=E["C2source"]; Cnat=E["C2natural"]; Ccand=E["C2"]; Ccross=E["C2cross"]
    p0=np.array([(y,x) for y in [-2,0,2] for x in [-2,0,2]])
    pa=np.array([(y,x) for y in range(-2,4) for x in range(-2,4)])
    pc=np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
    W=Z["conv3_w"].reshape(96,64,9)
    R0=spatial_cov(p0,p0,ell); Ra=spatial_cov(pa,pa,ell); Rc=spatial_cov(pc,pc,ell)
    Rcross=spatial_cov(pa,pc,ell)
    original=tensor_gram(W,Cnat,R0)
    rho=np.zeros(96)
    for d,weight in [((1,0),2),((0,1),2),((1,1),1),((1,-1),1)]:
        cross=tensor_gram(W,Cnat,spatial_cov(p0,p0+np.array(d),ell))
        rho+=weight*np.diag(cross)/np.maximum(np.diag(original),1e-12)/6
    rho=np.clip(rho,0,.99)
    Wa=np.zeros((96,64,36))
    loc={tuple(p):i for i,p in enumerate(pa)}
    for k,(y,x) in enumerate(p0):
        for oy in [0,1]:
            for ox in [0,1]:
                Wa[:,:,loc[(y+oy,x+ox)]]+=.25*W[:,:,k]
    gavg=tensor_gram(Wa,Cnat,Ra)
    poolscale=np.sqrt(np.diag(original)*(rho+.491715*(1-rho))/np.maximum(np.diag(gavg),1e-12))
    poolscale=np.clip(poolscale,1.,1.6)
    Wa*=poolscale[:,None,None]
    gnat=tensor_gram(Wa,Cnat,Ra); gs=tensor_gram(Wa,Csrc,Ra)
    beta_nat=bias_from_center(CENT["m3"],np.sqrt(np.maximum(np.diag(gnat),1e-12)))
    beta_dark=Z["conv3_b"]+Z["conv3_w"].sum((2,3))@E["m2"]+beta_nat-CENT["beta3"]
    m3=normal_mean(beta_dark,np.sqrt(np.maximum(np.diag(gs),1e-12)))
    # Joint separable projection: source channel tensor and spatial tensor.
    Dch=Ccross@np.linalg.inv(Ccand+.006*np.diag(np.maximum(np.diag(Ccand),np.mean(np.diag(Ccand))*.05)))
    Dsp=Rcross@np.linalg.inv(Rc+.003*np.eye(9))
    Wp=np.einsum("aip,ij,pq->ajq",Wa,Dch,Dsp,optimize=True)
    gp=tensor_gram(Wp,Ccand,Rc)
    gain=np.clip(np.sqrt(np.maximum(np.diag(gs),1e-12)/np.maximum(np.diag(gp),1e-12)),.8,1.6)**.5
    Wp*=gain[:,None,None]
    gp=tensor_gram(Wp,Ccand,Rc)
    gx=tensor_gram(Wa,Ccross,Rcross,Wp)
    beta_p=bias_from_center(m3,np.sqrt(np.maximum(np.diag(gp),1e-12)))
    bp=beta_p-Wp.sum(2)@E["m2s"]
    Ks=threshold_geometry(gs,beta_dark)
    Kp=threshold_geometry(gp,beta_p)
    Kx=threshold_geometry(gx,beta_dark,beta_p,np.diag(gs),np.diag(gp))
    Klate=late_fused_kernel()
    Qlate=outgoing_metric(Klate)
    W4,_,_,_=residual_weights()
    Qres=outgoing_metric(W4)
    Q=.7*Qlate/np.trace(Qlate)+.3*Qres/np.trace(Qres)
    sel,D3,err=representatives_q(Ks,Kx,Kp,48,Q)
    m3s=m3[sel]
    C3=Kp[np.ix_(sel,sel)]
    np.savez("/work/middle_block.npz",c3_w=Wp[sel].reshape(48,32,3,3),c3_b=bp[sel],
             D3=D3,m3=m3,m3s=m3s,C3=C3,C3source=Ks,C3cross=Kx[:,sel],
             sel3=sel,ell3=max(.6,ell/2),late_kernel=Klate)
    print("c3 representatives",sel.tolist())
    print("c3 weighted tensor error",round(err,4))
    print("pool proxy scales",np.round(np.quantile(poolscale,[0,.25,.5,.75,1]),3))
    print("pool-centering constants",np.round(np.quantile(beta_nat-CENT["beta3"],[0,.25,.5,.75,1]),3))
    print("dark center ranges m2/m3",np.round(np.quantile(E["m2"],[0,.25,.5,.75,1]),3),
          np.round(np.quantile(m3,[0,.25,.5,.75,1]),3))
    print("c3 convolution bias/norm ranges",np.round(np.quantile(bp[sel],[0,.5,1]),3),
          np.round(np.quantile(np.linalg.norm(Wp[sel].reshape(48,-1),axis=1),[0,.5,1]),3))
''')
import sys
sys.path.insert(0,"/work")
import construct
construct.third_block()
