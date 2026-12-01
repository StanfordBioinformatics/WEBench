def make(R, scale=.85, mean=.72, attn=.25, soften=.70, reg=.045, tilt=.65):
    # Weight-space normals, their effective offsets on the positive pooled-feature cone, and radius descriptors.
    Z=scale*M@np.linalg.cholesky(R)
    s=np.linalg.norm(Z,axis=1); N=Z/s[:,None]; cos=(N@N.T).clip(-1,1)
    off=mean*M.sum(1)+attn*M@(R@W['attn_q'])+bias
    t=off/s
    P=ndtr(t); f=phi(t); k=P*t+f
    # length, tilt and even outer-product strengths per unit normal: s*k, s*P, s*f
    a=(D*(s*P))@N
    l=np.linalg.norm(a,axis=1); v=a/l[:,None]
    # Smooth the virtual pair of opposite normals when its contrast is weak.
    anchor=D@(s*k)+db
    width=np.sqrt(l*l + (soften*np.median(l))**2)
    z=tilt*anchor/width
    beta=2*ndtr(z)-1
    T2=2*phi(z)*l*l/width
    T0=2*phi(z)*width - .5*(1.-tilt)*anchor*beta
    # Decompose the rank-one even direction tensor, retaining length and suppressing signed tilt.
    H0=2*np.outer(k,k)
    H1=2*np.outer(P,P)*cos
    H2=np.outer(f,f)*cos**2
    ridge=reg*(.5+.5*(np.median(s)/s)**2)
    S=H0+H1+H2+np.diag(ridge)
    ang=v@N.T
    rhs=2*T0[:,None]*k+T2[:,None]*f*ang**2
    x=np.linalg.solve(S,rhs.T).T
    U=x/s
    return U,beta,dict(s=s,N=N,cos=cos,P=P,f=f,k=k,l=l,v=v,width=width,z=z,T2=T2,T0=T0,x=x,ang=ang,anchor=anchor)
