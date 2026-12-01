# WHY: Solve the structural damage model for the h-space class means m_c and the
# healthy rows R0_c, over a grid of the scalar ratios, and validate candidates by
# (a) nonnegativity of m_c (h = relu >= 0), (b) the damaged head predicting the
# stated mislabels on pseudo-photos h = m_c, (c) look-alike geometry (within-group
# cosines high), (d) plausibility of scales. All computed from the given weights only.
import numpy as np
D = np.load("/work/_public.npz"); W = {k: D[k] for k in D.files}
R1 = W["fc2_w"].copy(); b2 = W["fc2_b"].copy()
U = [0,1,4,7]; VA = [2,8,10]; VB = [5,9,11]
mis = np.array([0,1,3,3,4,6,6,7,3,6,3,6])
S_A = R1[VA].sum(0) + R1[3]
S_B = R1[VB].sum(0) + R1[6]

def solve(k, rA, rB, r3, r6):
    # per-class affine coefficients: m_c = A_c mbar + w_c
    A = np.zeros(12); Wc = np.zeros((12,128))
    for u in U:
        A[u] = 1.0; Wc[u] = R1[u]/k
    DA = k*(4 - 3*rA + r3); DB = k*(4 - 3*rB + r6)
    if abs(DA) < 1e-9 or abs(DB) < 1e-9: return None
    for v in VA:
        A[v] = 1 + 4*k*rA/DA; Wc[v] = R1[v]/k + (k*rA)*S_A/(k*DA)
    A[3] = 1 - 4*k*r3/DA;  Wc[3] = R1[3]/k - (k*r3)*S_A/(k*DA)
    for v in VB:
        A[v] = 1 + 4*k*rB/DB; Wc[v] = R1[v]/k + (k*rB)*S_B/(k*DB)
    A[6] = 1 - 4*k*r6/DB;  Wc[6] = R1[6]/k - (k*r6)*S_B/(k*DB)
    den = 12 - A.sum()
    if abs(den) < 1e-6: return None
    mbar = Wc.sum(0)/den
    M = np.outer(A, mbar) + Wc          # 12 x 128 class means
    R0 = k*(M - mbar[None,:])           # reconstructed healthy rows
    return M, mbar, R0

def cos(a,b): return a@b/np.linalg.norm(a)/np.linalg.norm(b)

rows=[]
for k in [0.3,0.5,0.7,1.0,1.4,2.0,3.0]:
  for rA in [0.05,0.1,0.2,0.3,0.5,0.8,1.2]:
    for rB in [0.05,0.1,0.2,0.3,0.5,0.8,1.2]:
      for r3 in [0.02,0.05,0.1,0.2,0.4,0.8]:
        for r6 in [0.02,0.05,0.1,0.2,0.4,0.8]:
          out = solve(k,rA,rB,r3,r6)
          if out is None: continue
          M, mbar, R0 = out
          negfrac = (M < -1e-9).mean(); negmax = -M.min()
          L = M @ R1.T + b2[None,:]         # damaged head on pseudo-photos
          pred = L.argmax(1)
          nmatch = int((pred == mis).sum())
          marg = np.array([L[d,mis[d]] - max(L[d,c] for c in range(12) if c!=mis[d]) for d in range(12)])
          wgA = np.mean([cos(M[2],M[8]),cos(M[2],M[10]),cos(M[8],M[10])])
          wgB = np.mean([cos(M[5],M[9]),cos(M[5],M[11]),cos(M[9],M[11])])
          xg = np.mean([cos(M[a],M[b]) for a in VA for b in VB])
          uA = M[VA].sum(0)+M[3]; uA/=4
          rows.append(dict(k=k,rA=rA,rB=rB,r3=r3,r6=r6,negfrac=negfrac,negmax=negmax,
                           nmatch=nmatch,minmar=marg.min(),wgA=wgA,wgB=wgB,xg=xg,
                           mnorm=np.linalg.norm(M,axis=1).mean(),uApos=np.mean(uA>0),
                           mbarme=mbar.mean()))
import pandas as pd
df = pd.DataFrame(rows)
print("total:",len(df))
print("\n=== candidates with nmatch==12, sorted by negfrac then min margin ===")
g = df[df.nmatch==12].sort_values(['negfrac','negmax'])
print(g.head(20).to_string())
print("\n=== candidates with negfrac==0 (all m_c >= 0), sorted by nmatch then min margin ===")
g2 = df[df.negfrac==0].sort_values(['nmatch','minmar'],ascending=[False,False])
print(g2.head(25).to_string())
print("\n=== best compromise: negfrac<0.02 and nmatch>=10 ===")
g3 = df[(df.negfrac<0.02)&(df.nmatch>=10)].sort_values(['nmatch','negfrac'],ascending=[False,True])
print(g3.head(25).to_string())
df.to_csv("/work/grid1.csv",index=False)
