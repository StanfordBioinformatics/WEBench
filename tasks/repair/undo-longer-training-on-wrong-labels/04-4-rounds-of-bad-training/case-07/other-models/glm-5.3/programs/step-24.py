# WHY: Validate the fc1-damage direction model and build the mechanism-based repair.
# MODEL: fine-tune damage ΔF1 = -Σ_b κ_b d_b μ_b^T with d_b = w_b - w_{T(b)} (u-space,
# known) and μ_b = breed-b mean trunk feature (g-space, unknown). Since g >= 0
# (attention pooling of ReLU features), μ_b >= 0 componentwise, so if the surviving
# projection γ_b = F1^T û_b is still aligned with +μ_b it must be mostly NONNEGATIVE.
# Controls (unaffected pairs) give the healthy baseline Γ1 for ||F1^T û||; the members'
# deficit u_b = 1 - ||γ_b||/Γ1 estimates the damage fraction, and adding
# s_b û_b γ_b^T with s_b = u_b/((1-u_b)||d_b||) restores the projection to Γ1
# (exactly cancelling the modelled damage). fc2 damage is a small shrinkage of the
# member residual rows plus an equal-magnitude boost of the target rows (batch
# gradient bookkeeping), repaired by restoring residuals and de-boosting targets.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
F1 = D['fc1_w']; b1 = D['fc1_b']; W = D['fc2_w']; b2 = D['fc2_b']
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; Tmap={0:9,4:3,5:9,6:9,8:3,11:3}; groups={3:[4,8,11],9:[0,5,6]}
nm=['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']

# --- direction validation: nonnegativity of gamma ---
def gamma_of(dvec):
    u = dvec/np.linalg.norm(dvec)
    return F1.T@u, u
print("nonnegativity test (gamma = F1^T u_hat):")
ctrl_pairs=[(1,2),(1,7),(1,10),(2,7),(2,10),(7,10)]
frac_ctrl=[]
for (i,j) in ctrl_pairs:
    g,_ = gamma_of(W[i]-W[j])
    frac_ctrl.append((g<0).mean())
print("  controls: frac negative comps =", np.round(frac_ctrl,3), " mean %.3f"%np.mean(frac_ctrl))
for b in mem:
    g,_ = gamma_of(W[b]-W[Tmap[b]])
    print("  member %2d (%s): frac negative = %.3f  ||gamma|| = %.3f" % (b,nm[b],(g<0).mean(),np.linalg.norm(g)))

# --- fc2 repair ---
mW = W.mean(0)
E = {a: W[a]-mW for a in range(12)}
nE = {a: np.linalg.norm(E[a]) for a in range(12)}
G2 = np.mean([nE[a] for a in una])
print("\nfc2 residual norms: una %s ; G2(baseline)=%.3f" % (np.round([nE[a] for a in una],3), G2))
Db = {}
Wnew = W.copy()
for b in mem:
    f = G2/nE[b]-1
    Db[b] = f*E[b]
    Wnew[b] = W[b] + Db[b]
for t,ms in groups.items():
    Wnew[t] = W[t] - sum(Db[b] for b in ms)
dW2 = Wnew - W
print("member restorations ||D_b||:", {nm[b]: round(float(np.linalg.norm(Db[b])),3) for b in mem})
print("target de-boost norms:", {nm[t]: round(float(np.linalg.norm(sum(Db[b] for b in groups[t]))),3) for t in groups})
print("||dW2||_F = %.3f (||W||_F=%.3f)" % (np.linalg.norm(dW2), np.linalg.norm(W)))

# --- fc1 repair (using fc2-repaired rows for the damage direction d*) ---
gam_ctrl=[]
for (i,j) in ctrl_pairs:
    g,_ = gamma_of(W[i]-W[j])   # una rows unchanged by repair
    gam_ctrl.append(np.linalg.norm(g))
G1 = np.mean(gam_ctrl)
print("\ncontrol ||F1^T u||: %s  G1(baseline)=%.3f" % (np.round(gam_ctrl,3), G1))
Ub=[]; Sb=[]; Gam=[]
print("member fc1 repair:")
for b in mem:
    d = Wnew[b]-Wnew[Tmap[b]]
    nd = np.linalg.norm(d)
    uhat = d/nd
    g = F1.T@uhat
    ng = np.linalg.norm(g)
    u = np.clip(1-ng/G1, 0.0, 0.9)
    s = u/((1-u)*nd)
    Ub.append(uhat); Sb.append(s); Gam.append(g)
    print("  %2d %s: ||d*||=%.3f ||gamma||=%.3f u=%.3f s=%.3f  |s|*||gamma||=%.3f" % (b,nm[b],nd,ng,u,s,s*ng))
# optional: also target-side? no (damage only on member directions). Build rank-12 factors:
U1 = np.zeros((128,12)); V1 = np.zeros((12,129))
for k,(b) in enumerate(mem):
    U1[:,k] = Sb[k]*Ub[k]
    V1[k,:128] = Gam[k]
    V1[k,128] = 0.0
dF1 = U1@V1
print("||dF1||_F = %.3f  (||F1||_F = %.3f)" % (np.linalg.norm(dF1), np.linalg.norm(F1)))
# verify projection restoration
F1n = F1 + dF1
for k,b in enumerate(mem):
    d = Wnew[b]-Wnew[Tmap[b]]; uhat=d/np.linalg.norm(d)
    print("  member %2d: ||F1_new^T u|| = %.3f (target %.3f)" % (b, np.linalg.norm(F1n.T@uhat), G1))
U2 = np.eye(12); V2 = np.zeros((12,129)); V2[:,:128] = dW2
np.savez('/work/answer.npz', U1=U1,V1=V1,U2=U2,V2=V2)
np.savez('/work/cand_base.npz', U1=U1,V1=V1,U2=U2,V2=V2)
# also save variants: Gamma1 = 1.5 and 2.2
for G1v,tag in [(1.5,'lo'),(2.2,'hi')]:
    U1v = np.zeros((128,12)); V1v = np.zeros((12,129))
    for k,b in enumerate(mem):
        d = Wnew[b]-Wnew[Tmap[b]]; nd=np.linalg.norm(d); uhat=d/nd
        g = F1.T@uhat; ng=np.linalg.norm(g)
        u = np.clip(1-ng/G1v,0.0,0.9); s=u/((1-u)*nd)
        U1v[:,k]=s*uhat; V1v[k,:128]=g
    np.savez('/work/cand_%s.npz'%tag, U1=U1v,V1=V1v,U2=U2,V2=V2)
    print("variant %s: ||dF1||=%.3f"%(tag,np.linalg.norm(U1v@V1v)))
# zero-fc1 variant (fc2 only) for comparison
np.savez('/work/cand_fc2only.npz', U1=np.zeros((128,12)),V1=np.zeros((12,129)),U2=U2,V2=V2)
print("saved: answer.npz (base) + variants lo/hi/fc2only")
print("max|U1|=%.3g max|V1|=%.3g max|V2|=%.3g" % (np.abs(U1).max(), np.abs(V1).max(), np.abs(V2).max()))
