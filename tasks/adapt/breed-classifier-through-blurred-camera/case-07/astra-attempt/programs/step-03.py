# WHY: Solve least squares between linear kernel operators, using the known
# blur and a stated multiscale spatial prior. No images, outputs, or activations are used.
import numpy as np
from scipy.linalg import solve
z = np.load("/work/source_weights.npz")
b = z["cam_blur"]
N = 64
def reflect_index(i,n):
    i = np.asarray(i) % (2*n-2)
    return np.where(i<n, i, 2*n-2-i)
def blur_matrix(n,taps):
    B=np.zeros((n,n))
    r=len(taps)//2
    for j in range(n):
        for k,v in enumerate(taps):
            B[j,reflect_index(j+k-r,n)]+=v
    return B
def shifts(n,k,stride):
    S=np.zeros((k,(n+stride-1)//stride,n))
    for a in range(k):
        for j in range(S.shape[1]):
            q=stride*j+a-k//2
            if 0<=q<n: S[a,j,q]=1
    return S
B=blur_matrix(N,b)
Sy,Sx=shifts(N,3,2),shifts(N,5,2)
scales=np.array([.5,1,2,4,8,16,32,64.])
distance=np.arange(N)[:,None]-np.arange(N)[None,:]
def inner(A,C,D):
    return np.einsum("api,ij,bpj->ab",A,C,D,optimize=True)/A.shape[1]
def matrices(alpha,boundaries=True):
    Y,X=Sy,Sx
    if not boundaries:
        Y=Sy[:,4:-4]; X=Sx[:,4:-4]
    AY,AX=Y@B,X@B
    R=np.zeros((15,15)); T=R.copy(); Q=R.copy()
    weights=scales**alpha
    weights/=weights.sum()
    for s,weight in zip(scales,weights):
        C=np.exp(-distance**2/(2*s*s))
        R+=weight*np.kron(inner(AY,C,AY),inner(AX,C,AX))
        T+=weight*np.kron(inner(AY,C,Y),inner(AX,C,X))
        Q+=weight*np.kron(inner(Y,C,Y),inner(X,C,X))
    return R,T,Q
def transform(R,T):
    # Enforce sum(new kernel) = sum(source kernel) for each colour component.
    u=np.ones((15,1))
    block=np.block([[R,u],[u.T,np.zeros((1,1))]])
    return solve(block,np.vstack([T,u.T]),assume_a="sym")[:15]
w=z["conv1_w"].reshape(-1,15)
save={}
for alpha in (0.,.5,1.):
    for boundary in (False,True):
        R,T,Q=matrices(alpha,boundary)
        F=transform(R,T)
        v=w@F.T
        e=np.einsum("ni,ij,nj->",v,R,v)-2*np.einsum("ni,ij,nj->",v,T,w)+np.einsum("ni,ij,nj->",w,Q,w)
        e0=np.einsum("ni,ij,nj->",w,R-2*T+Q,w)
        name=f"a{alpha}_b{int(boundary)}"
        save[name]=F
        print(name, "kernel norm ratio",np.linalg.norm(v)/np.linalg.norm(w),
              "max weight",np.max(np.abs(v)),
              "relative operator error",np.sqrt(e/np.einsum("ni,ij,nj->",w,Q,w)),
              "uncorrected error",np.sqrt(e0/np.einsum("ni,ij,nj->",w,Q,w)),
              "Gram condition",np.linalg.cond(R))
np.savez("/work/first_projection_analysis.npz",**save)
