# WHY: Compute weight-only controllability/observability Gramians and common spectral structure; no input sequences or activations are evaluated.
import numpy as np
from scipy.linalg import solve_discrete_lyapunov, block_diag
S=np.load("/work/sources.npz"); D=np.load("/work/structure.npz")
np.set_printoptions(precision=9,suppress=False,linewidth=180)
out={}
for p in ("A","B"):
    lin=D[p+"_lin"]; non=D[p+"_non"]; M=D[p+"_M"]; U=D[p+"_U"]
    b=(1-D[p+"_z"])*D[p+"_d"]
    G=np.column_stack([U,b])
    R=S[p+"_W_hh"].reshape(3,64,64)
    C=np.vstack([S[p+"_V"][:,lin], R[:,non][:,:,lin].reshape(-1,len(lin))])
    P=solve_discrete_lyapunov(M,G@G.T)
    Q=solve_discrete_lyapunov(M.T,C.T@C)
    ep, vp=np.linalg.eigh((P+P.T)/2)
    eq=np.linalg.eigvalsh((Q+Q.T)/2)
    print(p,"controllability eigvals",ep[::-1])
    print(p,"observability eigvals",eq[::-1])
    # The square-root factors are derived entirely from weight matrices.
    L=vp*np.sqrt(np.maximum(ep,0))[None,:]
    hs=np.sqrt(np.maximum(np.linalg.eigvalsh(L.T@Q@L),0))[::-1]
    print(p,"Hankel singular values",hs)
    print(p,"bias norm",np.linalg.norm(b),"C norm",np.linalg.norm(C))
    ev,left=np.linalg.eig(M)
    inp=np.linalg.solve(left,G)
    print(p,"modal input row norms, abs eigenvalue, real, imag")
    for k in np.argsort(np.linalg.norm(inp,axis=1))[::-1]:
        print("% .6e %.9f % .9f % .9f"%(np.linalg.norm(inp[k]),abs(ev[k]),ev[k].real,ev[k].imag))
    out[p+"_P"]=P; out[p+"_Q"]=Q; out[p+"_C"]=C; out[p+"_G"]=G
np.savez("/work/gramians.npz",**out)
