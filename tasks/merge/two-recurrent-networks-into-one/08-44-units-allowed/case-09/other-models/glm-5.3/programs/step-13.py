# WHY: Weight-only linear-system analysis of each source's backbone (the units with constant
# gates r=z=0.5). Linearizing h_t = 0.5*tanh(W_in x + b_in + 0.5(G h + b_hn)) + 0.5 h gives
# h_t = M h + Bx + d with M=0.25G+0.5I, B=0.5W_in, d=0.5b_in+0.25b_hn. I compute the reachable
# subspace dimension (Krylov), the observability through the maps that feed the core units and
# the readout, and the Hankel singular values (balanced truncation) - for A, B, and the combined
# (shared-backbone) system. This tells how many GRU units the backbone really needs.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov
D = dict(np.load("/work/srcs.npz"))
np.set_printoptions(linewidth=200, suppress=True, precision=6)

def get_sys(src):
    Wih=D[f"{src}_W_ih"]; Whh=D[f"{src}_W_hh"]; bih=D[f"{src}_b_ih"]; bhh=D[f"{src}_b_hh"]; V=D[f"{src}_V"]
    H=64
    core = np.where(np.linalg.norm(Wih[:H],axis=1)>0)[0]
    bb = np.setdiff1d(np.arange(H), core)
    G = Whh[2*H:][np.ix_(bb,bb)]
    Win = Wih[2*H:][bb]; bin_ = bih[2*H:][bb]; bhn = bhh[2*H:][bb]
    n=len(bb)
    M = 0.25*G + 0.5*np.eye(n)
    B = 0.5*Win                                  # n x 8
    d = 0.5*bin_ + 0.25*bhn                      # n
    C = np.vstack([Whh[:H][np.ix_(core,bb)],     # W_hr rows (core) reading backbone
                   Whh[H:2*H][np.ix_(core,bb)],  # W_hz
                   Whh[2*H:][np.ix_(core,bb)],   # W_hn
                   V[:,bb]])                     # readout
    return M,B,d,C,core,bb

for src in ["A","B"]:
    M,B,d,C,core,bb = get_sys(src)
    n=M.shape[0]
    print(f"########## {src}: backbone n={n}, core={len(core)} ##########")
    print("spectral radius of M:", np.abs(np.linalg.eigvals(M)).max(), " eig M:", np.round(np.sort_complex(np.linalg.eigvals(M)).real[:8],4))
    Baug = np.column_stack([B, d])   # n x 9 (x and constant 1)
    # Krylov reachability
    K = [Baug]
    for j in range(1, n):
        K.append(M @ K[-1])
    Kmat = np.hstack(K)
    s = np.linalg.svd(Kmat, compute_uv=False)
    print("Krylov sv:", np.round(s,8))
    print("Krylov rank at tol 1e-10,1e-8,1e-6,1e-4:", [int((s>t).sum()) for t in [1e-10,1e-8,1e-6,1e-4]])
    # observability of reachable part: project onto reachable subspace, then compute Hankel sv there
    U,sk,Vt = np.linalg.svd(Kmat, full_matrices=False)
    r = int((sk>1e-10*sk[0]).sum())
    Vr = U[:, :r]                     # orthonormal basis of reachable subspace (state coords)
    # reduced exact system on reachable subspace
    Mr = Vr.T @ M @ Vr; Br = Vr.T @ Baug; dr = Vr.T @ d if False else None
    Cr = C @ Vr
    # check M maps reachable into reachable
    resid = np.linalg.norm(M @ Vr - Vr @ Mr)/np.linalg.norm(M)
    print("invariance residual:", resid)
    # Hankel singular values of reduced system (inputs 9 incl const)
    P = solve_discrete_lyapunov(Mr, Br@Br.T)
    Q = solve_discrete_lyapunov(Mr.T, Cr.T@Cr)
    hv = np.sqrt(np.maximum(np.linalg.eigvals(P@Q).real,0))[::-1]
    hv = np.sort(hv)[::-1]
    print("reachable dim:", r)
    print("Hankel sv (balanced):", np.round(hv,8))
    # cumulative error bound for truncation to k
    for k in range(1, min(r,20)+1):
        print(f"  k={k}: bound-sum={hv[k:].sum():.3e}")

# Combined system: state (h_A, h_B), same inputs; outputs both signal sets
MA,BA,dA,CA,coreA,bbA = get_sys("A"); MB,BB2,dB,CB,coreB,bbB = get_sys("B")
Mcomb = np.block([[MA,np.zeros((len(bbA),len(bbB)))],[np.zeros((len(bbB),len(bbA))),MB]])
Bcomb = np.vstack([np.column_stack([BA,dA]), np.column_stack([BB2,dB])])
Ccomb = np.block([[CA, np.zeros((CA.shape[0],CB.shape[1]))],[np.zeros((CB.shape[0],CA.shape[1])), CB]])
K=[Bcomb]
for j in range(1, Mcomb.shape[0]):
    K.append(Mcomb@K[-1])
Kmat=np.hstack(K); s=np.linalg.svd(Kmat,compute_uv=False)
print("########## COMBINED ##########")
print("combined Krylov sv:", np.round(s[:30],8))
print("combined Krylov rank at 1e-10,1e-8,1e-6:", [int((s>t).sum()) for t in [1e-10,1e-8,1e-6]])
U,sk,_ = np.linalg.svd(Kmat, full_matrices=False); r=int((sk>1e-10*sk[0]).sum())
Vr=U[:,:r]
Mr=Vr.T@Mcomb@Vr; Br=Vr.T@Bcomb; Cr=Ccomb@Vr
P=solve_discrete_lyapunov(Mr,Br@Br.T); Q=solve_discrete_lyapunov(Mr.T,Cr.T@Cr)
hv=np.sort(np.sqrt(np.maximum(np.linalg.eigvals(P@Q).real,0)))[::-1]
print("combined reachable dim:", r)
print("combined Hankel sv:", np.round(hv,8))
