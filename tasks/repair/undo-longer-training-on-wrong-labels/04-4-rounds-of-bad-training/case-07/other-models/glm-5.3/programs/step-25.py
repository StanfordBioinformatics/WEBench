# WHY: Same mechanism-based repair, with the verification fixed (dF1 is the augmented
# 128x129 delta: rows = h-units, cols = g-units + bias). Save base + variants.
import numpy as np
np.set_printoptions(precision=3, suppress=True, linewidth=200)
D = np.load('/work/weights.npz')
F1 = D['fc1_w']; b1 = D['fc1_b']; W = D['fc2_w']; b2 = D['fc2_b']
una=[1,2,7,10]; mem=[0,4,5,6,8,11]; Tmap={0:9,4:3,5:9,6:9,8:3,11:3}; groups={3:[4,8,11],9:[0,5,6]}
nm=['Birm','Bomb','BSho','GrPy','Hava','Pers','Ragd','RuBl','Samo','Siam','Sphy','Whea']

# --- fc2 repair (as before) ---
mW = W.mean(0)
E = {a: W[a]-mW for a in range(12)}
nE = {a: np.linalg.norm(E[a]) for a in range(12)}
G2 = np.mean([nE[a] for a in una])
Db = {}
Wnew = W.copy()
for b in mem:
    f = G2/nE[b]-1
    Db[b] = f*E[b]
    Wnew[b] = W[b] + Db[b]
for t,ms in groups.items():
    Wnew[t] = W[t] - sum(Db[b] for b in ms)
dW2 = Wnew - W
U2 = np.eye(12); V2 = np.zeros((12,129)); V2[:,:128] = dW2
print("||dW2||_F = %.3f ; member restorations %s" % (np.linalg.norm(dW2), {nm[b]: round(float(np.linalg.norm(Db[b])),3) for b in mem}))

ctrl_pairs=[(1,2),(1,7),(1,10),(2,7),(2,10),(7,10)]
def build(G1v):
    U1v = np.zeros((128,12)); V1v = np.zeros((12,129))
    info=[]
    for k,b in enumerate(mem):
        d = Wnew[b]-Wnew[Tmap[b]]; nd=np.linalg.norm(d); uhat=d/nd
        g = F1.T@uhat; ng=np.linalg.norm(g)
        u = np.clip(1-ng/G1v,0.0,0.9); s=u/((1-u)*nd)
        U1v[:,k]=s*uhat; V1v[k,:128]=g
        info.append((b,nd,ng,u,s))
    return U1v,V1v,info

gam_ctrl=[np.linalg.norm(F1.T@((W[i]-W[j])/np.linalg.norm(W[i]-W[j]))) for i,j in ctrl_pairs]
G1 = np.mean(gam_ctrl)
print("G1 baseline = %.3f" % G1)
for G1v, tag in [(G1,'base'), (1.5,'lo'), (2.2,'hi'), (1e9,'full')]:
    U1v,V1v,info = build(G1v)
    dF1_aug = U1v@V1v
    F1n = F1 + dF1_aug[:, :128]
    ok=[]
    for k,b in enumerate(mem):
        d = Wnew[b]-Wnew[Tmap[b]]; uhat=d/np.linalg.norm(d)
        ok.append(np.linalg.norm(F1n.T@uhat))
    print("variant %-4s: ||dF1||=%.3f ; restored ||F1n^T u||=%s" % (tag, np.linalg.norm(dF1_aug), np.round(ok,3)))
    np.savez('/work/cand_%s.npz'%tag, U1=U1v,V1=V1v,U2=U2,V2=V2)
import shutil
shutil.copy('/work/cand_base.npz','/work/answer.npz')
A=np.load('/work/answer.npz')
print("answer.npz: max|U1|=%.3g max|V1|=%.3g max|V2|=%.3g finite=%s" % (
    np.abs(A['U1']).max(), np.abs(A['V1']).max(), np.abs(A['V2']).max(),
    all(np.isfinite(A[k]).all() for k in ['U1','V1','U2','V2'])))
np.savez('/work/cand_fc2only.npz', U1=np.zeros((128,12)),V1=np.zeros((12,129)),U2=U2,V2=V2)
np.savez('/work/cand_zero.npz', U1=np.zeros((128,12)),V1=np.zeros((12,129)),U2=np.zeros((12,12)),V2=np.zeros((12,129)))
print("saved cand_base (as answer), lo, hi, full, fc2only, zero")
