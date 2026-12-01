# WHY: Estimate the damage magnitudes kappa_b with two independent estimators:
# (E1) stat-matching: choose c so gamma_b + c*mu_hat_b matches control statistics
#      (norm ~1.82, sum ~-1.61, positive-part ratio ~0.83) of healthy directions;
# (E2) common-channel: the healthy head should have ~zero common-feature logit
#      response (W2 s ~ 0, s = column sums of F1). The damage moves s by
#      -sum(kappa_b smu_b d_b); solve least squares for the repair that zeroes
#      W2_rep (s' + sum(c_b smu_b d_b)). Agreement of E1 and E2 validates the model.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
F1 = D['fc1_w']; b1 = D['fc1_b']; W = D['fc2_w']; b2 = D['fc2_b']
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; Tmap={0:9,4:3,5:9,6:9,8:3,11:3}
ctrl=[(1,2),(1,7),(1,10),(2,7),(2,10),(7,10)]
nm=['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']

# fc2 repair (strength 1) for direction reference
mW = W.mean(0); E={a: W[a]-mW for a in range(12)}
nE={a: np.linalg.norm(E[a]) for a in range(12)}; G2=np.mean([nE[a] for a in una])
Wn = W.copy(); Db={}
for b in mem:
    f = max(G2/nE[b]-1,0.0); Db[b]=f*E[b]; Wn[b]=W[b]+Db[b]
for t,ms in {3:[4,8,11],9:[0,5,6]}.items(): Wn[t]=W[t]-sum(Db[b] for b in ms)

# control stats
stats=[]
for i,j in ctrl:
    u=(Wn[i]-Wn[j]); u/=np.linalg.norm(u); g=F1.T@u
    stats.append((np.linalg.norm(g), g.sum(), np.linalg.norm(np.maximum(g,0))/np.linalg.norm(g)))
stats=np.array(stats); print("control stats (norm, sum, posratio):"); print(stats.round(3))
tgt_stats = stats.mean(0); print("targets:", tgt_stats.round(3))

# member gammas with repaired directions
res={}
for b in mem:
    d = Wn[b]-Wn[Tmap[b]]; nd=np.linalg.norm(d); u=d/nd
    g = F1.T@u
    posneg = np.maximum(-g,0); p=np.linalg.norm(posneg)
    mu_hat = posneg/p
    res[b]=dict(u=u,g=g,mu=mu_hat,p=p,smu=mu_hat.sum(),nd=nd)
    print("member %2d: ||g||=%.3f sum=%+.2f posr=%.3f | smu=%.2f"%(b,np.linalg.norm(g),g.sum(),
          np.linalg.norm(np.maximum(g,0))/np.linalg.norm(g), res[b]['smu']))

# E1: grid search c per member
print("\nE1 stat-matching:")
cE1={}
for b in mem:
    r=res[b]; best=None
    for c in np.linspace(0,3,601):
        g2 = r['g'] + c*r['mu']
        st = np.array([np.linalg.norm(g2), g2.sum(), np.linalg.norm(np.maximum(g2,0))/max(np.linalg.norm(g2),1e-9)])
        err = ((st-tgt_stats)/np.array([1.8,1.6,0.15]))**2 @ np.ones(3)/3
        if best is None or err<best[0]: best=(err,c)
    cE1[b]=best[1]
    print("  member %2d: c=%.3f (err %.3f)"%(b,best[1],best[0]))

# E2: common-channel least squares
s = F1.sum(0)   # column sums of F1 (128-vector in h-space? no: F1 is [h,g]? check shape)
print("\nF1 shape:", F1.shape, " (rows=h-units, cols=g-units)")
s = F1.sum(axis=0)  # sum over h-units -> g-space? NO: careful
# F1[h,g]; column sums over h -> s[g]. But our d_b are h-space vectors; the damage
# in the "sum over h" channel: sum_h DeltaF1[h,g] = -sum_b kappa_b d_b[h] * mu_b[g],
# summed over h: -sum_b kappa_b (sum_h d_b[h]) mu_b[g]. That's not what we want.
# The relevant common channel: response to a shift of g along all-ones: F1^T 1_g? No --
# the "sum(gamma)" statistic = sum_h gamma[h] where gamma = F1^T u (g-space? no).
# gamma_b = F1^T u_b is indexed by g (columns of F1). sum_g gamma_b[g] = u_b^T F1 1_g
#   = u_b . (F1 @ ones_g) = u_b . (row sums of F1) -> an h-space vector!
rowsum = F1 @ np.ones(128)   # h-space vector: F1[h,:] summed over g
print("||rowsum|| = %.3f" % np.linalg.norm(rowsum))
# damage in rowsum: Delta rowsum = -sum_b kappa_b d_b * (mu_b . 1) = -sum_b kappa_b smu_b d_b
A = np.stack([res[b]['u']*res[b]['nd']*res[b]['smu'] for b in mem],1)  # 128x6: d_b*smu
print("design matrix A (d_b*smu) column norms:", np.linalg.norm(A,axis=0).round(2))
# healthy assumption: W2n rowsum ~ 0. Solve least squares for kappa tilde:
B = -(Wn @ rowsum)   # 12-vector; want Wn (rowsum + A k) ~ 0 -> Wn A k = -Wn rowsum
k,_,_,_ = np.linalg.lstsq(Wn@A, -Wn@rowsum, rcond=None)
print("Wn@rowsum =", (Wn@rowsum).round(3))
print("kappa_tilde (E2):", k.round(3))
pred = Wn@(rowsum + A@k)
print("residual Wn@rowsum_repaired:", pred.round(3), " norm %.3f (was %.3f)"%(np.linalg.norm(pred), np.linalg.norm(Wn@rowsum)))
cE2 = {b: k[i]/res[b]['smu'] for i,b in enumerate(mem)}
print("E2 kappa_b:", {nm[b]: round(float(cE2[b]),3) for b in mem})
print("E1 kappa_b:", {nm[b]: round(float(cE1[b]),3) for b in mem})
print("ratio E2/E1:", {nm[b]: round(float(cE2[b]/max(cE1[b],1e-9)),2) for b in mem})
np.savez('/work/est2.npz', mu=np.stack([res[b]['mu'] for b in mem]),
         u=np.stack([res[b]['u'] for b in mem]), nd=np.array([res[b]['nd'] for b in mem]),
         cE1=np.array([cE1[b] for b in mem]), cE2=np.array([cE2[b] for b in mem]),
         smu=np.array([res[b]['smu'] for b in mem]), mem=np.array(mem))
