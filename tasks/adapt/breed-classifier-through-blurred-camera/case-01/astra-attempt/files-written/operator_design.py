
import numpy as np

def reflection(i,n):
    i=np.mod(i,2*(n-1))
    return np.where(i<n,i,2*(n-1)-i)

def axis_basis(n, stride, offsets, taps, freq):
    centers=np.arange(0,n,stride)
    p=centers[:,None]+np.asarray(offsets)[None,:]
    valid=(p>=0)&(p<n)
    ids=reflection(p[:,:,None]+np.arange(-(len(taps)//2),len(taps)//2+1)[None,None,:],n)
    phase=ids-centers[:,None,None]
    return np.sum(np.exp(1j*freq[:,None,None,None]*phase[None,:,:,:])*taps[None,None,None,:],axis=-1)*valid[None,:,:]

def pairgram(a,b):
    return np.einsum("fia,fib->fab",a.conj(),b)/a.shape[1]

def coefficient_projection(blur, shape=(3,5), n=64, stride=2, alpha=2.5,
                           target_blur=None, N=192, dc=True, cutoff=0.):
    freq=np.fft.fftfreq(N)*2*np.pi
    y=np.arange(shape[0])-shape[0]//2
    x=np.arange(shape[1])-shape[1]//2
    bb=np.asarray(blur)
    tb=np.array([1.]) if target_blur is None else np.asarray(target_blur)
    by=axis_basis(n,stride,y,bb,freq); bx=axis_basis(n,stride,x,bb,freq)
    ty=axis_basis(n,stride,y,tb,freq); tx=axis_basis(n,stride,x,tb,freq)
    g_y=pairgram(by,by); g_x=pairgram(bx,bx)
    h_y=pairgram(by,ty); h_x=pairgram(bx,tx)
    q_y=pairgram(ty,ty); q_x=pairgram(tx,tx)
    r2=4*np.sin(freq[:,None]/2)**2+4*np.sin(freq[None,:]/2)**2
    S=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-cutoff*r2)
    S/=S.sum()
    def combine(a,b):
        return np.einsum("uv,uab,vcd->acbd",S,a,b,optimize=True).real.reshape(np.prod(shape),np.prod(shape))
    G=combine(g_y,g_x); H=combine(h_y,h_x); Q=combine(q_y,q_x)
    G=(G+G.T)/2; Q=(Q+Q.T)/2
    T=np.linalg.solve(G,H)
    if dc:
        v=np.ones((np.prod(shape),1))
        Gi_v=np.linalg.solve(G,v)
        T+=Gi_v@((v.T-v.T@T)/(v.T@Gi_v))
    return T,G,H,Q,S,freq

def transform(k,T):
    sh=k.shape
    return (k.reshape(-1,sh[-2]*sh[-1])@T.T).reshape(sh)

def energy(k,M):
    a=k.reshape(-1,M.shape[0])
    return np.einsum("ia,ab,ib->",a,M,a)

def discrepancy(k,kp,G,H,Q):
    a=k.reshape(-1,Q.shape[0]); b=kp.reshape(-1,Q.shape[0])
    return np.einsum("ia,ab,ib->",b,G,b)-2*np.einsum("ia,ab,ib->",b,H,a)+np.einsum("ia,ab,ib->",a,Q,a)
