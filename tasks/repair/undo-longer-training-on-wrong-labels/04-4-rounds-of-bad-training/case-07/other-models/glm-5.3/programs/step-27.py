# WHY: Estimate the fc1 damage magnitudes c_b = kappa_b*||d_b|| from weight statistics.
# Model: gamma_b = F1^T u_b = gamma_b^healthy - c_b mu_b (+ cross terms), mu_b >= 0.
# Estimator A (sum-matching): mu_hat_b = pos(-gamma_b)/||pos(-gamma_b)||, and choose
# c_b so the corrected sum matches the control mean sum.
# Estimator B (norm-matching): choose c_b so ||gamma_b + c_b mu_hat_b|| matches the
# control mean norm. Compare A and B for consistency; report corrected statistics.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
F1 = D['fc1_w']; W = D['fc2_w']
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; Tmap={0:9,4:3,5:9,6:9,8:3,11:3}
ctrl=[(1,2),(1,7),(1,10),(2,7),(2,10),(7,10)]
nm=['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']

# fc2-repaired rows for direction d_b
mW = W.mean(0); E={a: W[a]-mW for a in range(12)}
nE={a: np.linalg.norm(E[a]) for a in range(12)}; G2=np.mean([nE[a] for a in una])
Wn = W.copy(); Db={}
for b in mem:
    f = max(G2/nE[b]-1,0.0); Db[b]=f*E[b]; Wn[b]=W[b]+Db[b]
for t,ms in {3:[4,8,11],9:[0,5,6]}.items():
    Wn[t]=W[t]-sum(Db[b] for b in ms)

# control statistics (una rows, unchanged by repair)
sums=[]; norms=[]; fracneg=[]
for i,j in ctrl:
    u=(Wn[i]-Wn[j]); u/=np.linalg.norm(u)
    g=F1.T@u
    sums.append(g.sum()); norms.append(np.linalg.norm(g)); fracneg.append((g<0).mean())
print("controls: sums %s (mean %.2f) norms %s (mean %.2f) fracneg %s (mean %.2f)"%(
    np.round(sums,2),np.mean(sums),np.round(norms,2),np.mean(norms),np.round(fracneg,2),np.mean(fracneg)))
Sbar, Nbar = np.mean(sums), np.mean(norms)

print("\nmember analysis (u_b from repaired fc2 rows):")
res={}
for b in mem:
    d = Wn[b]-Wn[Tmap[b]]; nd=np.linalg.norm(d); u=d/nd
    g = F1.T@u
    posneg = np.maximum(-g,0); p=np.linalg.norm(posneg)
    mu_hat = posneg/p if p>0 else np.zeros(128)
    smu = mu_hat.sum()
    cA = (Sbar - g.sum())/smu          # sum-matching
    # norm-matching: ||g + c mu||^2 = Nbar^2 -> c^2 - 2pc + (||g||^2-Nbar^2)=0
    disc = p*p - (np.linalg.norm(g)**2 - Nbar**2)
    cB = p - np.sqrt(max(disc,0.0)) if disc>=0 else np.nan
    gA = g + cA*mu_hat; gB = g + cB*mu_hat
    print("  %2d %s: ||g||=%.3f sum=%+.2f p=%.3f smu=%.2f | cA=%.3f cB=%.3f"%(b,nm[b],np.linalg.norm(g),g.sum(),p,smu,cA,cB))
    print("      corrected A: norm=%.3f sum=%+.2f fracneg=%.2f | corrected B: norm=%.3f sum=%+.2f fracneg=%.2f"%(
        np.linalg.norm(gA),gA.sum(),(gA<0).mean(),np.linalg.norm(gB),gB.sum(),(gB<0).mean()))
    res[b]=dict(mu=mu_hat,cA=cA,cB=cB,u=u,g=g,p=p)
# also cross-term table: cos(d_b, d_b') within groups
print("\ncross-term cosines d_b.d_b'/(||.||||.||):")
for t,ms in {3:[4,8,11],9:[0,5,6]}.items():
    for i in range(len(ms)):
        for j in range(i+1,len(ms)):
            di=Wn[ms[i]]-Wn[t]; dj=Wn[ms[j]]-Wn[t]
            print("  group %d: cos(d_%d,d_%d)=%.3f"%(t,ms[i],ms[j],di@dj/np.linalg.norm(di)/np.linalg.norm(dj)))
np.savez('/work/fc1_est.npz',
         mu=np.stack([res[b]['mu'] for b in mem]),
         cA=np.array([res[b]['cA'] for b in mem]),
         cB=np.array([res[b]['cB'] for b in mem]),
         u=np.stack([res[b]['u'] for b in mem]),
         g=np.stack([res[b]['g'] for b in mem]),
         mem=np.array(mem))
print("\nsaved estimates. cA:", np.round([res[b]['cA'] for b in mem],3))
print("cB:", np.round([res[b]['cB'] for b in mem],3))
print("geo-mean c:", np.round([np.sqrt(abs(res[b]['cA']*res[b]['cB'])) for b in mem],3))
