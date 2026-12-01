# WHY: Construct analytic Fourier-weighted kernel projections and measure coefficient loss, without evaluating any network.
import numpy as np
np.set_printoptions(precision=4, suppress=True, linewidth=180)
w = np.asarray(W["conv1_w"], dtype=np.float64)
U = np.array([[1,1,1],[1,0,-1],[1,-2,1]], dtype=float)
U /= np.linalg.norm(U,axis=1,keepdims=True)
wc = np.einsum("ac,ocij->oaij", U, w).reshape(32,3,15)
src = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
tgt = np.array([(y,x) for y in range(-1,2) for x in range(-1,2)])
keep = np.array([i for i,(_,x) in enumerate(src) if abs(x)<=1])
N = 512
freq = 2*np.pi*np.fft.fftfreq(N)
fy,fx = np.meshgrid(freq,freq,indexing="ij")
colour_weights = np.array([1.0,0.08,0.03])
for beta in [2.0,2.4,2.8]:
    spectrum = ((2*np.pi/64)**2 + fx*fx + fy*fy)**(-beta/2)
    cov = np.fft.ifft2(spectrum).real
    cov /= cov[0,0]
    ds = src[:,None,:]-src[None,:,:]
    C = cov[ds[:,:,0]%N, ds[:,:,1]%N]
    A = C[np.ix_(keep,keep)]
    B = C[np.ix_(keep,np.arange(15))]
    P = np.linalg.solve(A,B)
    q = np.linalg.solve(A,np.ones(9))
    q /= q.sum()
    P += q[:,None]*(1-P.sum(axis=0))[None,:]
    vt = np.einsum("ts,ocs->oct",P,wc)
    m = wc.sum(axis=2)
    base = m[:,:,None]*q[None,None,:]
    ac = vt-base
    e_src = np.einsum("ocs,st,oct,c->o",wc,C,wc,colour_weights)
    e_base = np.einsum("ocs,st,oct,c->o",base,A,base,colour_weights)
    e_ac = np.einsum("ocs,st,oct,c->o",ac,A,ac,colour_weights)
    ratio = (e_src-e_base)/np.maximum(e_ac,1e-30)
    gain = np.sqrt(np.maximum(ratio,0))
    gain[ratio<=0] = 1
    matched = base + gain[:,None,None]*ac
    def error(v):
        embedded = np.zeros_like(wc)
        embedded[:,:,keep] = v
        d = wc-embedded
        return np.sqrt(np.einsum("ocs,st,oct,c->o",d,C,d,colour_weights)/e_src)
    print("\nbeta",beta,"lag correlations",cov[0,:5])
    print("filter: source metric norm, raw error, gain, rescaled error")
    print(np.column_stack((np.sqrt(e_src),error(vt),gain,error(matched))))
    if beta==2.4:
        print("Redistribution of top-left omitted coefficient:\n",P[:,0].reshape(3,3))
        print("Redistribution of middle-left omitted coefficient:\n",P[:,5].reshape(3,3))
        print("Minimum-norm unit-sum kernel:\n",q.reshape(3,3))
        print("Max RGB-sum error:",np.max(np.abs(vt.sum(axis=2)-m)))
