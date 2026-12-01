# WHY: The readout-alignment objective for each reader group has the form tr(M_g · E(T12)) with a
# COMMON matrix E; the optimal T12 for a weighted combination of groups uses the combined weight
# sum_g w_g M_g. I compute T12 optimal for the OUTPUT rows only (A_o+B_o), and with a small gate
# weight, then build candidate networks from the best reduced model (BT w=0.1).
import numpy as np
import scipy.linalg as sla

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}
j = np.load('/work/joint.npz')
A_v=j['A_v']; B_v=j['B_v']; CA_v=j['CA_v']; CB_v=j['CB_v']
coreA=j['coreA']; coreB=j['coreB']
m=16; k=12; Tn=256
Bx=B_v[:,:8].copy(); d_v=B_v[:,8].copy()
C_all=np.vstack([CA_v,CB_v])
vstar=np.linalg.solve(np.eye(m)-A_v,d_v)

def p_same(kk): return sum(max(0,L-kk) for L in range(8,49))/(41*28)
Ea2=79024/(33*4096); var3=88200/(49*4096)/3
def Psp(kk): return {0:6/75,1:3/75,2:1/75}.get(kk,0.0)
def rlag(a_,b_,kk):
    if a_!=b_: return 0.25*Ea2*Psp(kk) if {a_,b_}=={6,7} else 0.0
    if a_<=2: return (1/3)*p_same(kk)
    if a_<=5: return var3 if kk==0 else 0.0
    return (0.75*Ea2 if a_==7 else Ea2)*Psp(kk)
M=512
wgrid=2*np.pi*np.arange(M)/M
Sgrid=np.zeros((M,8,8))
for a_ in range(8):
    for b_ in range(8):
        Sgrid[:,a_,b_]=rlag(a_,b_,0)+2*sum(rlag(a_,b_,kk)*np.cos(kk*wgrid) for kk in range(1,49))
ew=np.exp(1j*wgrid)
Im=np.eye(m); Ik=np.eye(k)
Gv=np.linalg.solve(ew[:,None,None]*Im[None]-A_v[None], np.broadcast_to(Bx,(M,m,8)).copy())
def det_sim(A,d,T=Tn):
    xs=np.zeros((T,A.shape[0])); s=np.zeros(A.shape[0])
    for t in range(T): s=A@s+d; xs[t]=s
    return xs
ftr=(det_sim(A_v,d_v)-vstar).T     # 16 x 256

mb=np.load('/work/models_best.npz')
A_r=mb['A_r']; B_r=mb['B_r']; d_r=mb['d_r']
ur=np.linalg.solve(np.eye(k)-A_r,d_r)
gd=(det_sim(A_r,d_r)-ur).T         # k x 256
Gr=np.linalg.solve(ew[:,None,None]*Ik[None]-A_r[None], np.broadcast_to(Ik,(M,k,k)).copy())
P_xz=np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gr.conj()).real/M
P_zz=np.einsum('mik,mkl,mjl->ij',Gr,Sgrid,Gr.conj()).real/M
P_r=P_zz

def optT12(wts):
    # combined M matrix: sum over selected reader rows of c c^T
    Csel=np.vstack([w*C_all[a:b] for w,(a,b) in wts])
    Ms=Csel.T@Csel
    # objective: tr(Ms (fd - T gd)(fd - T gd)^T) + 256 tr(Ms (P_full - T P_xz^T - P_xz T^T + T P_zz T^T))
    M = ftr@gd + Tn*(P_xz.T)      # careful: derivative of tr(Ms T P_zz T^T) etc.
    # J(T) = tr(Ms (F - T G)(F - T G)^T) + 256 tr(Ms (Pff - T Pxz^T - Pxz T^T + T Pzz T^T))
    # dJ/dT = -2 Ms F G^T + 2 Ms T G G^T - 512 Ms Pxz^T + 512 Ms T Pzz = 0
    # => Ms T (G G^T + 256 Pzz) = Ms (F G^T + 256 Pxz^T)
    # => T = (Ms (F G^T + 256 Pxz^T)) (GG^T + 256 Pzz)^{-1}  ... solve per column with Ms
    GG=gd.T@gd + Tn*P_zz
    RHS=C_all.T@0  # placeholder
    # Solve: Ms T GG = Ms (F G^T + 256 Pxz^T) -> T GG = (F G^T + 256 Pxz^T) if Ms invertible;
    # Ms is rank<=8 (output rows only) -> use pseudo-inverse formulation instead:
    # minimize J: solution T* = argmin -> use least squares on the normal equations with Ms
    FG = ftr@gd + Tn*P_xz.T
    # J(T) = tr(Ms (D_T)) where D_T = (F-TG)(F-TG)^T + 256(...)  ; minimize over T
    # Equivalent: T* = (Ms FG)(Ms GG + 256 Ms Pzz?)... do it numerically: J is quadratic in T.
    def Jval(T):
        D1=(ftr - T@gd); D2=(P_xz - T@P_zz)   # 16x256, 16x12
        E1=D1@D1.T; E2=D2@D2.T
        return np.trace(Ms@(E1 + Tn*E2))
    # quadratic in T: J = const + tr(Ms(T GG T^T - 2 T ... )) solve linear system
    # dJ/dT = 2 Ms (T GG - FG') where FG' = ftr@gd + 256*P_xz  (check sign of P_xz term)
    FGp = ftr@gd + Tn*P_xz
    # solve Ms X = Ms FGp ... use: T = argmin => Ms T GG = Ms FGp. Since Ms PSD:
    # T = pinv(Ms) Ms FGp GG^{-1} = FGp GG^{-1} if we ignore Ms's rank deficiency? No:
    # the correct stationarity: Ms T GG - Ms FGp = 0 -> T = (Ms^{1/2})^+ ... use least squares:
    L=np.linalg.cholesky(Ms + 1e-12*np.eye(m))
    # minimize ||L^T (T GG - FGp)||_F -> T GG = (L^{-1}...)... simply: T = lsq solution of
    # Ms T GG = Ms FGp  ->  minimize ||Ms^{1/2}(T GG - FGp)||_F
    S=sla.sqrtm(Ms).real
    T,*_=np.linalg.lstsq(np.kron(GG.T, S), (S@FGp).ravel(), rcond=None)
    return T.reshape(m,k), Jval

groups={'A_g':(0,48),'B_g':(48,96),'A_o':(96,100),'B_o':(100,104)}
for tag,wts in [('outonly',[('A_o',(96,100)),('B_o',(100,104))]),
                ('out+g0.05',[('A_o',(96,100)),('B_o',(100,104)),(0.05,'A_g',(0,48)),(0.05,'B_g',(48,96))]),
                ('all',[('A_g',(0,48)),('B_g',(48,96)),('A_o',(96,100)),('B_o',(100,104))])]:
    wts2=[(w,t[1],t[2]) if len(t)==3 else (1.0,t[0],t[1]) for t in wts]
    T12,_=optT12(wts2)
    # evaluate per group
    line=[]
    for g,(a,b) in groups.items():
        Cg=C_all[a:b]
        Ed=((Cg@(ftr-T12@gd))**2).sum()
        Ef=Tn*np.trace(Cg@(P_xz - T12@P_zz)@(P_xz - T12@P_zz).T@Cg.T) if False else \
           Tn*np.trace((Cg@(P_xz-T12@P_zz))@(P_xz-T12@P_zz).T@Cg.T)
        # correct Ef: E[(C(x - T z)(x-Tz)^T C^T)] with cov(x-Tz) = P_full - T Pzx - Pxz T^T + T Pzz T^T
        Pxx=np.einsum('mik,mkl,mjl->ij',Gv,Sgrid,Gv.conj()).real/M
        Pt=Pxx - T12@P_xz.T - P_xz@T12.T + T12@P_zz@T12.T
        Ef=Tn*np.trace(Cg@Pt@Cg.T)
        eA=np.sqrt((Ed+Ef)/(256*4*1.147)) if g=='A_o' else (np.sqrt((Ed+Ef)/(256*4*1.129)) if g=='B_o' else None)
        line.append(f"{g}: E={eA:.4f}" if eA else f"{g}: rms={np.sqrt((Ed+Ef)/(256*(b-a))):.4f}")
    print(f"[{tag}] " + " | ".join(line))
    np.savez(f'/work/T12_{tag}.npz', T12=T12)
