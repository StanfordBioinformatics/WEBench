# WHY: weights-only analysis: under a Gram-derived Gaussian model (class-mean logit pattern = kappa*G e_k, logit noise cov = G), integrate orthant probabilities to see how preservation/redirect accuracy of the merged layer depends on the tilt alpha and on bias corrections
import numpy as np, time
from scipy.stats import multivariate_normal as mvn
np.set_printoptions(precision=3, suppress=True, linewidth=220)
fc2_w = np.asarray(W["fc2_w"], dtype=np.float64)
red = np.asarray(W["redirect"]).astype(int)
Wc = fc2_w - fc2_w.mean(0)
G = Wc @ Wc.T
src = red[:,0]; tgt = red[:,1]
grp = np.zeros(20, int)
for gi,(s,t) in enumerate(red): grp[s]=gi; grp[t]=gi
D2 = np.array([np.sum((fc2_w[s]-fc2_w[t])**2) for s,t in red])

def orth(mu, S):
    # P(mu + Z > 0), Z~N(0,S)
    S = (S+S.T)/2 + 1e-10*np.eye(len(mu))
    return float(mvn(mean=np.zeros(len(mu)), cov=S, allow_singular=True).cdf(mu, maxpts=20000*len(mu), abseps=2e-4, releps=2e-4))

def acc20(kappa, c, N):
    out = []
    for k in range(20):
        B = np.zeros((19,20)); js=[j for j in range(20) if j!=k]
        for i,j in enumerate(js): B[i,k]=1; B[i,j]=-1
        mean = kappa*G[:,k] + c
        out.append(orth(B@mean, B@N@B.T))
    return np.array(out)

def acc_merged(A, a, kappa, c, N):
    # A: 10x20 mixing of logits, a: 10 biases. returns per-class accuracy (20,)
    out = np.zeros(20)
    for k in range(20):
        g = grp[k]
        B = np.zeros((9,10)); js=[j for j in range(10) if j!=g]
        for i,j in enumerate(js): B[i,g]=1; B[i,j]=-1
        mean = kappa*G[:,k] + c
        M = B@A
        out[k] = orth(M@mean + B@a, M@N@M.T)
    return out

def mixA(alpha):
    A = np.zeros((10,20))
    for gi,(s,t) in enumerate(red):
        A[gi,s] = alpha; A[gi,t] = 1-alpha
    return A

N1 = G.copy()
N2 = G@G * (np.trace(G)/np.trace(G@G))
t0=time.time()
for noise_name, N in [("iso(G)", N1), ("G^2", N2)]:
    for off in ["lda","zero"]:
        print(f"==== noise {noise_name}, offsets {off} ====")
        for kappa in [1.2, 1.6, 2.0, 2.6]:
            c = -kappa*np.diag(G)/2 if off=="lda" else np.zeros(20)
            a20 = acc20(kappa, c, N)
            line = f"kappa={kappa:.1f} A20={a20.mean()*100:5.1f} | "
            base = None
            for alpha in [0.5, 0.47, 0.44, 0.40, 0.30]:
                A = mixA(alpha)
                pc = acc_merged(A, np.zeros(10), kappa, c, N)
                P = pc[tgt].mean()*100; R = pc[src].mean()*100
                if base is None: base=(P,R)
                line += f"a={alpha:.2f}: P={P:5.1f} R={R:5.1f} (dP={P-base[0]:+.1f},dR={R-base[1]:+.1f}) | "
            print(line)
        print("time", time.time()-t0)
