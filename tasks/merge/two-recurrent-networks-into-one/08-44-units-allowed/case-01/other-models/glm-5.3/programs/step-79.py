# WHY: Fix the prediction shapes and build the final candidate networks with the LS-optimal reader
# rows W (both unweighted and gate-downweighted variants), then verify the predicted errors.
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
M=768
wgrid=2*np.pi*np.arange(M)/M
Sgrid=np.zeros((M,8,8))
for a_ in range(8):
    for b_ in range(8):
        Sgrid[:,a_,b_]=rlag(a_,b_,0)+2*sum(rlag(a_,b_,kk)*np.cos(kk*wgrid) for kk in range(1,49))
Sw,Se=np.linalg.eigh(Sgrid)
SqrtS=np.einsum('mij,mj,mjk->mik',Se,np.sqrt(np.maximum(Sw,0)),np.swapaxes(Se,1,2))
ew=np.exp(1j*wgrid)
Im=np.eye(m); Ik=np.eye(k)
Gv=np.linalg.solve(ew[:,None,None]*Im[None]-A_v[None], np.broadcast_to(Bx,(M,m,8)).copy())
D0=np.matmul(Gv, SqrtS)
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
Dv=np.matmul(Gr, np.matmul(np.broadcast_to(B_r,(M,k,8)).copy(), SqrtS))  # M x k x 8

c=np.sqrt(256.0/M)
X=np.vstack([gd.T, c*Dv.reshape(-1,k)]).real
Y=np.vstack([(C_all@ftr).T, c*np.einsum('ij,mjl->mil',C_all,D0).reshape(-1,104)]).real
XtX=X.T@X + 1e-10*np.eye(k)
Wt=np.linalg.solve(XtX, X.T@Y)
W_ls=Wt.T
res=X@Wt-Y
groups={'A_g':(0,48),'B_g':(48,96),'A_o':(96,100),'B_o':(100,104)}
for g,(a,b) in groups.items():
    print(f"  {g}: rms err {np.sqrt((res[:,a:b]**2).mean()):.5f}")

# predicted E_A/E_B for output rows
def pred_E(Wrows, Crows):
    Ed=((Crows@ftr - Wrows@gd)**2).sum()
    Ef=(256.0/M)*((np.einsum('ij,mjl->mil',Crows,D0)-np.einsum('ij,mjl->mil',Wrows,Dv))**2).real.sum()
    return np.sqrt((Ed+Ef)/(256*4*(1.147 if Crows.shape[0]==4 else 1.129)))
print("[LS] E_A=%.4f E_B=%.4f" % (pred_E(W_ls[96:100],C_all[96:100]), pred_E(W_ls[100:],C_all[100:])))

Ws={'LS':W_ls}
for gtag,gam in [('w05',0.5),('w02',0.2)]:
    r=np.ones(104); r[0:96]=gam
    Wt_g=np.linalg.solve(XtX, X.T@(Y*np.sqrt(r)[None,:]))
    W_g=Wt_g.T; Ws[gtag]=W_g
    res_g=X@Wt_g-Y
    print(f"[{gtag}] A_o rms {np.sqrt((res_g[:,96:100]**2).mean()):.5f} B_o rms {np.sqrt((res_g[:,100:]**2).mean()):.5f} A_g {np.sqrt((res_g[:,0:48]**2).mean()):.5f} B_g {np.sqrt((res_g[:,48:96]**2).mean()):.5f}")

# ------- build the merged network with free reader rows -------
def build_free(A_r,B_r,d_r,W,fname,target=0.005):
    ur=np.linalg.solve(np.eye(k)-A_r,d_r); off=vstar-T12_dummy(W,ur)
    P_r=(256.0/M)*np.einsum('mik,mkl,mjl->ij',Gr,Sgrid,Gr.conj()).real/M
    xs=det_sim(A_r,d_r)
    env=np.abs(xs).max(axis=0)+6*np.sqrt(np.diag(P_r)); kappa=target/env.max()
    H=44
    W_ih=np.zeros((3*H,8)); b_ih=np.zeros(3*H)
    W_hh=np.zeros((3*H,H)); b_hh=np.zeros(3*H)
    V=np.zeros((8,H)); c=np.zeros(8)
    # off computed via a dummy T12 is wrong; compute directly below
    return None
def T12_dummy(W,ur):
    return np.zeros((m,1))
print("(build with free W handled in next block)")
np.savez('/work/Wrows.npz', W_ls=W_ls, W_w05=Ws['w05'], W_w02=Ws['w02'])
# store the required quantities for building
np.savez('/work/build_aux.npz', ftr=ftr, gd=gd, D0_sq=None)
print("saved Wrows.npz")
