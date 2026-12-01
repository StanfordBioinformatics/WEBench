# WHY: Derive analytic, DC-constrained kernel projections and measure only quadratic discrepancies between weight tensors.
import numpy as np
from scipy.linalg import block_diag
z = np.load("/work/source_weights.npz")
w = z["conv1_w"].reshape(32,45)
dc = z["conv1_w"].sum((2,3))
print("DC weight Gram:", dc.T @ dc)
print("DC Gram eigensystem:", np.linalg.eigh(dc.T @ dc))
coords = np.array([(y,x) for y in range(-1,2) for x in range(-2,3)])
sel = np.array([i for i,(y,x) in enumerate(coords) if abs(x)<=1])
ix = np.concatenate([sel+15*c for c in range(3)])
D = np.kron(np.eye(3), np.ones((1,9)))
n = 256
f = 2*np.pi*np.fft.fftfreq(n)
fy,fx=np.meshgrid(f,f,indexing="ij")
r2=fx**2+fy**2
diff=coords[:,None,:]-coords[None,:,:]
masks=[]
for y in range(0,64,2):
    for x in range(0,64,2):
        pos=coords+np.array([y,x])
        masks.append(np.all((pos>=0)&(pos<64),axis=1).astype(float))
masks=np.array(masks)
pad=masks.T@masks/len(masks)
def spatial(alpha, blur):
    spec=(r2+(2*np.pi/64)**2)**(-alpha/2)*np.exp(-blur**2*r2)
    ac=np.fft.ifft2(spec).real
    ac/=ac[0,0]
    return ac[diff[:,:,0]%n,diff[:,:,1]%n]*pad
L=np.ones((3,3))/3
def metric(alpha,blur,chromatic_extra=0.0,rho=0.9):
    return (np.kron((1+2*rho)*L,spatial(alpha,blur))+
            np.kron((1-rho)*(np.eye(3)-L),spatial(alpha+chromatic_extra,blur)))
def project(C, match_energy):
    A=C[np.ix_(ix,ix)]
    T=C[np.ix_(ix,np.arange(45))]
    p=np.linalg.solve(A,T@w.T).T
    H=np.linalg.solve(A,D.T)
    H=H@np.linalg.inv(D@H)
    base=dc@H.T
    p=p+(dc-p@D.T)@H.T
    con=p-base
    es=np.einsum("oi,ij,oj->o",w,C,w)
    eb=np.einsum("oi,ij,oj->o",base,A,base)
    ec=np.einsum("oi,ij,oj->o",con,A,con)
    scale=np.sqrt(np.maximum(es-eb,0)/np.maximum(ec,1e-30))
    if match_energy:
        p=base+scale[:,None]*con
    ep=np.einsum("oi,ij,oj->o",p,A,p)
    cross=np.einsum("oi,ij,oj->o",p,T,w)
    corr=cross/np.sqrt(es*ep)
    err=(es+ep-2*cross)/es
    return p,scale,corr,err,es,ep
for alpha,blur,extra in [(2,0.4,0),(2,0.5,0),(2,0.6,0),(2,0.5,0.5),(2.5,0.4,0.5)]:
    C=metric(alpha,blur,extra)
    for match in [False,True]:
        p,scale,corr,err,es,ep=project(C,match)
        print("\nprior",alpha,blur,extra,"energy match",match)
        print("contrast scaling:",np.round(scale,3))
        print("kernel correlations:",np.round(corr,3))
        print("relative squared discrepancy mean,max:",np.mean(err),np.max(err))
        print("norm ratio min/max:",np.sqrt(ep/es).min(),np.sqrt(ep/es).max())
        print("max DC error:",np.abs(p@D.T-dc).max())
# Store reusable algebraic ingredients, not any image or activation.
np.savez("/work/projection_geometry.npz",coords=coords,sel=sel,ix=ix,D=D,pad=pad)
