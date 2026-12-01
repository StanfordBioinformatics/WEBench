# WHY: Form weight-only Gram matrices and pooled filter-tensor contractions; no inputs or activations are evaluated.
import numpy as np
from scipy.special import ndtr, eval_hermitenorm, factorial
D=np.load("/work/folded.npz"); B=np.load("/work/bn_moments.npz")
F,b,A,c=[D[n] for n in ["F","b","A","c"]]
ga,be=B["gamma"],B["beta"]
g5=np.asarray(W["bn5_gamma"],float); b5=np.asarray(W["bn5_beta"],float)
V5=np.asarray(W["conv5_w"],float).reshape(128,-1)
R5=V5@V5.T
R5/=np.sqrt(np.diag(R5)[:,None]*np.diag(R5)[None,:])
t5=b5/g5
co5=[]
for n in range(1,13):
    co5.append(ndtr(t5) if n==1 else np.exp(-t5*t5/2)/np.sqrt(2*np.pi)*eval_hermitenorm(n-2,-t5)/np.sqrt(factorial(n)))
S5=sum(np.outer(q*g5,q*g5)*R5**(n+1) for n,q in enumerate(co5))
np.fill_diagonal(S5,B["v5"])
print("S5 eig range",np.linalg.eigvalsh(S5)[[0,-1]])
E=F.reshape(128,128,7)/ga[:,None,None]
metrics={}
for name,S in [("diagonal",np.diag(B["v5"])),("conv5_gram",S5)]:
    G0=np.einsum("ick,cd,jdk->ij",E,S,E,optimize=True)
    scale=np.sqrt(np.diag(G0))
    Es=E/scale[:,None,None]
    shifts=[]
    for delta in range(-6,7):
        lo=max(0,-delta); hi=min(7,7-delta)
        shifts.append(np.einsum("ick,cd,jdk->ij",Es[:,:,lo:hi],S,Es[:,:,lo+delta:hi+delta],optimize=True))
    shifts=np.stack(shifts)
    weights=np.array([8-abs(d) for d in range(-6,7)],float)/64
    # A common factor for eight independent columns is omitted.
    K1=np.einsum("d,dij->ij",weights,shifts)
    K2=np.einsum("d,dij->ij",weights,shifts**2)
    K4=np.einsum("d,dij->ij",weights,shifts**4)
    t=be/ga
    cs=[ndtr(t),np.exp(-t*t/2)/np.sqrt(4*np.pi),
        (t*t-1)*np.exp(-t*t/2)/np.sqrt(48*np.pi)]
    Ab=A*ga[None,:]
    C2=np.asarray(W["fc2_w"],float)
    C2-=C2.mean(0)
    M=C2.T@C2+np.diag(np.sum(C2*C2,axis=0))
    H=Ab.T@M@Ab
    print("\nmetric",name,"uncalibrated std quantiles",np.quantile(scale,[0,.25,.5,.75,1]))
    print("G0 eigenvalues",np.linalg.eigvalsh(shifts[6])[[0,1,10,64,127]])
    energies=[]
    for order,K,coef in zip([1,2,4],[K1,K2,K4],cs):
        K=K*np.outer(coef,coef)
        Q=Ab@K@Ab.T
        eig=np.maximum(np.linalg.eigvalsh(Q)[::-1],0)
        en=np.cumsum(eig)/eig.sum()
        energy=np.sum(H*K)
        energies.append(energy)
        print("order",order,"metric energy",energy,"fc1 energy fractions @5,10,20",en[[4,9,19]])
    print("relative tensor energies",np.array(energies)/sum(energies))
    metrics[name]=shifts
    np.savez("/work/metric_"+name+".npz",shifts=shifts,weights=weights,S=S,scale=scale)
mu6=B["mu6"]
print("\nBN scalar-coefficient fc1 offsets",np.quantile(c+A@mu6,[0,.1,.25,.5,.75,.9,1]))
np.savez("/work/objective_weights.npz",Ab=Ab,M=M,H=H,E=E,basebias=(b-be)/ga,
         source_t=be/ga,source_gamma=ga,source_beta=be)
