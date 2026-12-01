
# Stationary metric for gamma's higher-order terms: a Schur power of the sensor correlation
# at each lag for each order. This is exact for Gaussian/Hermite modes and an approximation
# for the bounded Jacobi modes, preserving PSD and the modal variance.
Csfft=(M@spec@M.T)*H[:,:,None,None]**2
corrs=np.fft.ifft2(Csfft,axes=(0,1)).real/np.sqrt(V[:,None]*V)
Cr=0.
for n in range(R.shape[1]):
    rn=R[:,n]/D
    Cr=Cr+rn[:,None]*rn*corrs**(n+2)
Sr=np.fft.fft2(Cr,axes=(0,1)).real
Gr=gram(Sr,0)
passband=((1+np.cos(xx))*(1+np.cos(yy))/4)**2
Guncurve=gram(Sr*(1-.47*passband[:,:,None,None]),0)
# Delta-method mean shift and equivalent noise power including signal-dependent variance
noise16=16*W['cam_noise'][0]**2; shot8=8*W['cam_noise'][1]**2
def nupow(c,p):
    return noise16*powmean(c,msen[c],V[c],p)+shot8*powmean(c,msen[c],V[c],p+1)
mqn=np.array([.25*g*(g-1)*nupow(c,g-2) for c,g in enumerate(gamma)])
qbar=meanq+mqn
qh=q0+.25*gamma*(gamma-1)*(1+msen/2)**(gamma-2)*nu
nueq=np.array([g**2/D[c]**2*nupow(c,2*g-2) for c,g in enumerate(gamma)])
def mqmat(n):
    return np.diag(np.outer(n,mask).reshape(45))
def rep(c):
    return np.repeat(c,15)
# Correlation of the kernel directions with the slowly varying sensor directions
v0=np.einsum('oi,ij,oj->o',ww,Gpp,ww)
inner=Gps0.reshape(45,3,15)
cw=np.outer([.23,.54,.23],[.06,.24,.40,.24,.06]).ravel()
flatdirs=np.kron(np.eye(3),cw[None,:])
flatvar=np.einsum('ci,ij,cj->c',flatdirs,Gss0,flatdirs)
corr=(ww@Gps0@flatdirs.T)/np.sqrt(v0[:,None]*flatvar)
corr=np.clip(corr,-1,1)
def angles(r):
    # interpolation of the two one-sided slopes by alignment with the rectifier normal
    a2=2/np.pi
    k=a2*(np.arcsin(r)+r*np.sqrt(np.maximum(0,1-r*r))-r)/(1-a2*r*r)
    # fraction of the hinge direction NOT covered by one-sided linearization
    taper=np.clip(1-k*k*(1-a2*r*r)/(1-a2),0,1)
    return k,taper
k,tap=angles(corr)
slope=1/D+Hd*(k-abs(k)*dhinge)
offset=Hd*(abs(k)*abs(corr))*(np.sign(k)*(qbar-qh)-habs)
gstd=np.sqrt(rem/(varh*Hd**2+rem))
# Decomposition of each source kernel into local color DC and a zero-DC detail part
dcwin=np.outer(np.array([.23,.54,.23]),np.array([.06,.24,.40,.24,.06]))
wdc=(s[:,:,None,None]*dcwin).reshape(32,45)
def quad(v,C):
    return v@C@v
def spatial():
    U=[];frac=[]; scale=[]; loss=[]
    for i,wi in enumerate(ww):
        tau=np.sqrt(gstd**2+(1-gstd**2)*tap[i])
        # Later hinge carry handles a portion of the correlated error. Leave most in the noise metric.
        tau*=1.0
        ni=nu+(nueq-nu)*tap[i]
        premean=slope[i]*qbar-offset[i]
        gramS=Gss0+mqmat(ni)+Guncurve*(rep(tau)[:,None]*rep(tau))
        BB=gramS+mean_gram(premean,premean)
        AA=Gps0+mean_gram(mu,premean)
        P=np.linalg.solve(BB,AA.T).T
        wp=wi@P; dp=wdc[i]@P; hp=wp-dp
        v1=quad(wp,BB)
        firstfrac=min(1,v1/v0[i])
        lam=1.3+3.*(1-firstfrac)
        P=np.linalg.solve(BB+(lam-1)*mqmat(ni),AA.T).T
        wp=wi@P; dp=wdc[i]@P; hp=wp-dp
        v1=quad(wp,BB)
        frac.append(wi@AA@wp/np.sqrt(v1*v0[i]))
        loss.append(v0[i]-v1)
        # Restore contrast in the detail direction rather than multiplying the accurately
        # transmitted image DC. Solve for the detail gain giving the desired kernel power.
        # Use a small contribution from DC so that chroma-only regularization is also gentle.
        detail=hp+.15*dp
        LD=max(quad(detail,BB),1e-9); cross=detail@BB@wp
        delta=max(0,v0[i]-v1)
        boost=(-cross+np.sqrt(cross**2+delta*LD))/LD
        boost=np.clip(boost,0,1.0)
        # Partial energy normalization: do not replace all irrecoverable signal with noise
        boost*=.93
        scale.append(boost)
        u=wp+boost*detail
        detail_frac=max(0.,1-quad(wdc[i],Gpp)/v0[i])
        shrink[i]=.62*detail_frac*quad(u,mqmat(ni))/np.sqrt(v0[i])
        U.append(u+.55*shrink[i]/np.sqrt(v0[i])*(u-dp))
    return np.array(U),np.array(frac),np.array(scale)
shrink=np.zeros(32)
U,frac,boost=spatial()
WY=U* np.repeat(slope,15,axis=1)
BY=b-shrink+ww@(np.outer(mu,mask).ravel()) - np.einsum('icp,ic,p->i',U.reshape(32,3,15),slope*qbar-offset,mask)
def sourceweights():
    return {k:W[k].copy() for k in W if not k.startswith('cam_')}
def first():
    a=sourceweights()
    a['conv1_w']=WY.reshape(w.shape).copy()
    a['conv1_b']=BY.copy()
    return a
