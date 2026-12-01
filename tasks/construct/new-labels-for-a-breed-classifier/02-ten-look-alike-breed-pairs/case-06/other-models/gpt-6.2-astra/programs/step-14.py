# WHY: Write the paired readout with regularized filter-normal tensor matching and a smaller within-pair scatter correction.
exec(open('/work/geom.py').read())
exec(open('/work/pooled.py').read())
np.set_printoptions(precision=3,suppress=True)
def build(G, scale, level, attn):
    # Incoming weight normals in the channel metric.
    Z=scale*M@np.linalg.cholesky(G)
    s=np.linalg.norm(Z,axis=1); N=Z/s[:,None]; cs=(N@N.T).clip(-1,1)
    t=(level*M.sum(1)+attn*(M@(G@W['attn_q']))+bias)/s
    P=ndtr(t); f=phi(t); k=t*P+f
    # For a rectifier, use a size, signed normal and even normal outer product.
    # Smooth the radius descriptors with phi/Phi to account for variation of filter tilt.
    a=(D*(s*P))@N
    length=np.linalg.norm(a,axis=1); v=a/length[:,None]; ang=(v@N.T).clip(-1,1)
    anchor=D@(s*k)+db
    width=np.hypot(length,.70*np.median(length))
    fac=length/width
    tilt=.65
    z=tilt*anchor/width
    beta=2*ndtr(z)-1
    # Two opposite virtual normals: positive even tensor and only a small residual signed target.
    T2=2*phi(z)*fac*length
    Qv=(D*s*f*ang)@N
    qvv=np.sum(Qv*v,1)
    signed=.75*(2*phi(z)*fac)[:,None]*(Qv-.5*((1-z*z)*fac**2*qvv)[:,None]*v)
    size=2*phi(z)*width-.5*(1.-tilt)*anchor*beta-.75*z*phi(z)*fac**2*qvv
    # Prefer attributing contrast to channels pointing to the corresponding side of the pair.
    modulation=beta[:,None]+(2*phi(z)*fac)[:,None]*ang*(P/k)
    prior=D*(modulation.clip(-1,1)-beta[:,None])
    # Solve solely between weight tensors: scalar length, vector, and rank-one projector.
    H=2*np.outer(k,k)+2*np.outer(P,P)*cs+np.outer(f,f)*cs**2
    r=.055*(.5+.5*(np.median(s)/s)**2)
    rhs=(2*size[:,None]*k+2*(signed@N.T)*P+T2[:,None]*f*ang**2+r*(prior*s))
    x=np.linalg.solve(H+np.diag(r),rhs.T).T
    U=x/s
    geom=dict(s=s,N=N,cos=cs,P=P,f=f,k=k)
    dc,dbc,_,_,_=pooled(C,D,geom,.85*np.median(length))
    # Mostly the signed-plus-even branch. The pooled correction is less sensitive to precise angles.
    mix=.80
    return C+mix*(beta[:,None]*D+U)+(1.-mix)*dc, c+mix*beta*db+(1.-mix)*dbc

G=.85*R+.15*rect(corr(M.T@M))
w0,b0=build(G, .92, .62, .19)
w1,b1=build(G, .76, .79, .28)
outw=(w0+w1)/2; outb=(b0+b1)/2
# A class-common affine function has no effect on the argmax.
outw-=outw.mean(0); outb-=outb.mean()
assert outw.shape==(10,128) and outb.shape==(10,)
assert outw.dtype==outb.dtype==np.float64 and np.isfinite(outw).all() and np.isfinite(outb).all()
np.savez('/work/answer.npz',new_fc2_w=outw,new_fc2_b=outb)
print('pair order',p.tolist())
print('row norms',np.linalg.norm(outw,axis=1))
print('bias',outb)
print('max absolute entry',max(abs(outw).max(),abs(outb).max()))
