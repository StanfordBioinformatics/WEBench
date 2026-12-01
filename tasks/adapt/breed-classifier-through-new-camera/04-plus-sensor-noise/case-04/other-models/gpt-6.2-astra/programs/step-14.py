# WHY: Build conv1 by boundary-aware projection of the blur/mix operator, with sensor noise and unresolved response curvature as regularizers.
code='''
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
corr=(ww@inner.mean(-1))/np.sqrt(v0[:,None]*V)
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
        tau*=.87
        ni=nu+(nueq-nu)*tap[i]
        premean=slope[i]*qbar-offset[i]
        gramS=Gss0+mqmat(ni)+Gr*(rep(tau)[:,None]*rep(tau))
        BB=gramS+mean_gram(premean,premean)
        AA=Gps0+mean_gram(mu,premean)
        P=np.linalg.solve(BB,AA.T).T
        wp=wi@P; dp=wdc[i]@P; hp=wp-dp
        v1=quad(wp,BB)
        frac.append(np.sqrt(v1/v0[i]))
        loss.append(v0[i]-v1)
        # Restore contrast in the detail direction rather than multiplying the accurately
        # transmitted image DC. Solve for the detail gain giving the desired kernel power.
        # Use a small contribution from DC so that chroma-only regularization is also gentle.
        detail=hp+.15*dp
        LD=max(quad(detail,BB),1e-9); cross=detail@BB@wp
        delta=max(0,v0[i]-v1)
        boost=(-cross+np.sqrt(cross**2+delta*LD))/LD
        boost=np.clip(boost,0,.60)
        # Partial energy normalization: do not replace all irrecoverable signal with noise
        boost*=.90
        scale.append(boost)
        U.append(wp+boost*detail)
    return np.array(U),np.array(frac),np.array(scale)
U,frac,boost=spatial()
WY=U* np.repeat(slope,15,axis=1)
BY=b+ww@(np.outer(mu,mask).ravel()) - np.einsum('icp,ic,p->i',U.reshape(32,3,15),slope*qbar-offset,mask)
def sourceweights():
    return {k:W[k].copy() for k in W if not k.startswith('cam_')}
def first():
    a=sourceweights()
    a['conv1_w']=WY.reshape(w.shape).copy()
    a['conv1_b']=BY.copy()
    return a
'''
open('/work/invert.py','w').write(code)
pre="""for _module in ['metric','spec','grams','curve','hinge','invert']:\n    exec(open('/work/'+_module+'.py').read())\n"""
open('/work/load_design.py','w').write(pre)
exec(pre)
print('D effective noise factor',np.round(nueq/nu,3),'q noise mean shift',np.round(mqn,5))
print('length ratios',np.round(frac,3),'detail boosts',np.round(boost,3),sep='\n')
print('slope range',slope.min(0),slope.max(0),'bias range',BY.min(),BY.max())
np.savez('/work/first.npz',**first())
