# WHY: Compute exact finite-support operator Gram matrices for the spatial/color inverse, averaging the true boundary masks.
code='''
freqshape=(K,K)
def axis_grams(d, N=64):
    inds=np.arange(0,N,2)[:,None]+d[None,:]
    valid=(inds>=0)&(inds<N)
    amp=lambda t: np.exp(1j*om*t[:,:,None])
    # phase uses offset from each conv1 center
    centers=np.arange(0,N,2)[:,None]
    iden=valid[:,:,None]*amp(inds-centers)
    filt=0j
    for i,h in zip(range(-5,6),blur):
        j=N-1-abs((inds+i)%(2*N-2)-(N-1))
        filt+=valid[:,:,None]*h*amp(j-centers)
    gram=lambda f,g: np.einsum('bik,bjk->ijk',f.conj(),g,optimize=True)/len(valid)
    return ([gram(f,g) for f,g in [(iden,iden),(iden,filt),(filt,filt)]], valid.T@np.ones((N//2,))/len(valid))
(gy,vy),(gx,vx)=axis_grams(np.arange(-1,2)),axis_grams(np.arange(-2,3))
mask=(vy[:,None]*vx[None,:]).reshape(-1)
pairmask=np.einsum('ij,kl->ikjl',gy[0][:,:,0].real,gx[0][:,:,0].real).reshape(15,15)
maskcov=pairmask-mask[:,None]*mask
def gram(spec,ind):
    val=np.einsum('ijy,klx,yxcd->cikdjl',gy[ind],gx[ind],spec,optimize=True)
    return val.real.reshape(45,45)/(K*K)
H1=np.cos(np.outer(om,np.arange(-5,6)))@blur
H=H1[:,None]*H1
cb=np.einsum('yxij,yx->ij',spec,H**2)/(K*K)
cu=M@cb@M.T
msen=M@mu
nu=16*(W['cam_noise'][0]**2+W['cam_noise'][1]**2*(.5+msen/4))
def mean_gram(a,b):
    return np.einsum('i,j,kl->ikjl',a,b,maskcov).reshape(45,45)
Gpp=gram(spec,0)+mean_gram(mu,mu)
Gps0=gram(spec@M.T,1)
Gss0=gram(M@spec@M.T,2)
Gnoise=np.diag(np.outer(nu,mask).flatten())
A=Gps0+mean_gram(mu,msen)
B=Gss0+Gnoise+mean_gram(msen,msen)
ww=w.reshape(32,45)
def projections(Gpp,A,B):
    w1=np.linalg.solve(B,A.T@ww.T).T
    v0=np.einsum('oi,ij,oj->o',ww,Gpp,ww)
    v1=np.einsum('oi,ij,oj->o',w1,B,w1)
    rho=np.sqrt(v1/v0)
    return w1, rho
'''
open('/work/grams.py','w').write(code)
exec(open('/work/metric.py').read());exec(open('/work/spec.py').read());exec(code)
w1,rho=projections(Gpp,A,B)
print('length ratio of projected kernels (linear camera, includes noise)')
print(np.round(rho,3))
print('inverse kernel sensor noise contribution to norm^2',np.round(np.einsum('oi,ij,oj->o',w1,Gnoise,w1),3))
