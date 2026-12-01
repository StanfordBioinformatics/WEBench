# WHY: Construct an even contrast branch by decomposing its desired direction tensors in the fixed fc1 filter bank.
exec(open('/work/geom.py').read())
np.set_printoptions(precision=2,suppress=True,linewidth=160)
code="""def make(R, scale=.85, mean=.72, attn=.25, soften=.70, reg=.045, tilt=.65):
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
"""
open('/work/even.py','w').write(code)
exec(code)
U,beta,hg=make(R)
globals().update(hg)
print('half-diff normal length, offset/width, signed mix',l,anchor/width,beta)
print('sizes and curvature strengths to match',T0,T2)
print('norm of U; norm of D;',np.linalg.norm(U,axis=1),np.linalg.norm(D,axis=1))
print('norm of centered-in-group contrast addition',np.linalg.norm((U-U.mean(0))+beta[:,None]*D,axis=1))
print('alignment with desired outer product, length match, signed leakage',
      np.sum(x*f*ang**2,axis=1)/T2,(x@k)/T0,np.linalg.norm((x*P)@N,axis=1)/l)
print('cos(U after removing mean,Upp=abs(D) after removing mean)')
def rowcent(X): return X-X.mean(1,keepdims=True)
def cosrow(X,Y):return (X*Y).sum(1)/(np.linalg.norm(X,axis=1)*np.linalg.norm(Y,axis=1))
print(cosrow(rowcent(U),rowcent(abs(D))))
