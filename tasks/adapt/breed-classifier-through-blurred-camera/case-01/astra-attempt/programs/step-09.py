# WHY: Build exact finite-image two-layer convolution coefficient Grams, including reflection and zero padding.
# This manipulates linear operators and weights only; it does not evaluate a network on any image.
import numpy as np, time
z=np.load("/work/source_weights.npz")
c=np.load("/work/analytic_joint.npz")
p=np.load("/work/normalization_prior.npz")
alpha=float(p["alpha"]); cov=p["cov"]; blur=z["cam_blur"]
N=192; f=np.fft.fftfreq(N)*2*np.pi
r2=4*np.sin(f[:,None]/2)**2+4*np.sin(f[None,:]/2)**2
S=(r2+(2*np.pi/64)**2)**(-alpha/2); S/=S.sum()
corr=np.fft.ifft2(S).real*N*N
chol=np.linalg.cholesky(cov)
def refl(q):
    q=q%126
    return q if q<64 else 126-q
def axis_maps(center, first_size, second_size):
    # Both convolution strides are two; center is measured on the original pixel grid.
    offsets1=np.arange(first_size)-first_size//2
    offsets2=np.arange(second_size)-second_size//2
    entries=[]
    for a,s2 in enumerate(offsets2):
        feature_index=center//2+s2
        if not (0<=feature_index<32): continue
        for h,s1 in enumerate(offsets1):
            image_index=2*feature_index+s1
            if not (0<=image_index<64): continue
            entries.append((a,h,image_index))
    pixels=sorted({q for a,h,i in entries for q in [i]+[refl(i+t) for t in range(-5,6)]})
    loc={v:i for i,v in enumerate(pixels)}
    A=np.zeros((second_size,first_size,len(pixels))); B=np.zeros_like(A)
    for a,h,i in entries:
        A[a,h,loc[i]]+=1.
        for t,v in zip(range(-5,6),blur): B[a,h,loc[refl(i+t)]]+=v
    return np.array(pixels),A,B
def dictionary(k,Ay,Ax):
    return np.einsum("jihw,ahy,bwx->iyxjab",k,Ay,Ax,optimize=True).reshape(3,-1,480)
groups=[(0,1),(4,1),(8,1),(12,11),(56,1),(60,1)]
G=np.zeros((480,480)); H=np.zeros_like(G); Q=np.zeros_like(G)
start=time.time()
for cy,ny in groups:
    py,Y,Yb=axis_maps(cy,3,5)
    for cx,nx in groups:
        px,X,Xb=axis_maps(cx,5,3)
        yy,xx=np.meshgrid(py,px,indexing="ij")
        yy=yy.ravel(); xx=xx.ravel()
        q=corr[(yy[:,None]-yy[None,:])%N,(xx[:,None]-xx[None,:])%N]
        D=dictionary(z["conv1_w"],Y,X)
        Dp=dictionary(c["conv1_w"],Yb,Xb)
        D=np.einsum("ic,ipk->cpk",chol,D,optimize=True)
        Dp=np.einsum("ic,ipk->cpk",chol,Dp,optimize=True)
        factor=ny*nx/256
        for j in range(3):
            Z=q@np.column_stack([D[j],Dp[j]])
            Q+=factor*(D[j].T@Z[:,:480])
            H+=factor*(Dp[j].T@Z[:,:480])
            G+=factor*(Dp[j].T@Z[:,480:])
    print("completed row type",cy,"elapsed",round(time.time()-start,2))
G=(G+G.T)/2; Q=(Q+Q.T)/2
def blocks(M):
    out=np.zeros_like(M)
    for j in range(32):
        sl=slice(15*j,15*(j+1))
        out[sl,sl]=M[sl,sl]
    return out
Gi=blocks(G); Hi=blocks(H); Qi=blocks(Q)
R=.25*(Qi+np.diag(np.diag(Qi)))
A=.5*G+Gi+R
B=.5*H+Hi+R
L=z["conv2_w"].reshape(64,480).T
Lp=np.linalg.solve(A,B@L)
C=np.kron(np.eye(32),np.ones((1,15)))
U=np.linalg.solve(A,C.T)
Lp+=U@np.linalg.solve(C@U,C@(L-Lp))
def objective(K):
    full=np.einsum("ao,ab,bo->",K,G,K)-2*np.einsum("ao,ab,bo->",K,H,L)+np.einsum("ao,ab,bo->",L,Q,L)
    individual=np.einsum("ao,ab,bo->",K,Gi,K)-2*np.einsum("ao,ab,bo->",K,Hi,L)+np.einsum("ao,ab,bo->",L,Qi,L)
    reg=np.einsum("ao,ab,bo->",K-L,R,K-L)
    return [full,individual,reg,.5*full+individual+reg]
for name,K in [
    ("source conv2",L),
    ("individual correction",np.load("/work/analytic_two_layer.npz")["conv2_w"].reshape(64,480).T),
    ("interior joint correction",c["conv2_w"].reshape(64,480).T),
    ("finite-border joint correction",Lp)]:
    print(name,"coefficient objective",np.round(objective(K),6),
          "relative weight change",np.linalg.norm(K-L)/np.linalg.norm(L))
ans={key:c[key].copy() for key in c.files}
ans["conv2_w"]=Lp.T.reshape(z["conv2_w"].shape)
np.savez("/work/analytic_finite.npz",**ans)
np.savez("/work/finite_kernel_metric.npz",G=G,H=H,Q=Q,Gi=Gi,Hi=Hi,Qi=Qi,R=R)
print("DC constraint maximum error",np.max(np.abs(C@(Lp-L))))
print("total seconds",time.time()-start)
