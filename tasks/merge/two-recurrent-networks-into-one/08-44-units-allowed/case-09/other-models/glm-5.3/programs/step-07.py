# WHY: Weight-space forensics: complete zero/nonzero pattern of every block (row-wise and
# column-wise), identifying 'core' units (nonzero W_hr rows), weak units, and how W_hn's 768
# zeros are distributed. This reveals the generator's construction and the exact reduction.
import numpy as np
D = dict(np.load("/work/srcs.npz"))
np.set_printoptions(linewidth=250, suppress=True, precision=6)

def blocks(src):
    Wih=D[f"{src}_W_ih"]; Whh=D[f"{src}_W_hh"]; bih=D[f"{src}_b_ih"]; bhh=D[f"{src}_b_hh"]; V=D[f"{src}_V"]
    H=64
    return dict(Wir=Wih[:H],Wiz=Wih[H:2*H],Win=Wih[2*H:],Whr=Whh[:H],Whz=Whh[H:2*H],Whn=Whh[2*H:],
                bir=bih[:H],biz=bih[H:2*H],bin_=bih[2*H:],bhr=bhh[:H],bhz=bhh[H:2*H],bhn=bhh[2*H:],V=V)

for src in ["A","B"]:
    b=blocks(src)
    print(f"################ {src} ################")
    zr=lambda M: np.where(np.linalg.norm(M,axis=1)==0)[0]
    zc=lambda M: np.where(np.linalg.norm(M,axis=0)==0)[0]
    for nm in ["Wir","Wiz","Win","Whr","Whz","Whn"]:
        print(f"{nm}: zero rows {zr(b[nm])}, zero cols {zc(b[nm])}")
    core = np.where(np.linalg.norm(b['Whr'],axis=1)>0)[0]
    print("core (nonzero Whr rows):", core)
    wk = np.where(np.linalg.norm(b['Whr'],axis=0)<3)[0]
    print("weak cols:", wk)
    # Whn zero pattern
    Z = (b['Whn']==0)
    print("Whn zero-pattern row nnz:", np.unique((~Z).sum(1)), " col nnz unique:", np.unique((~Z).sum(0)))
    print("Whn: for core rows, zero cols are:", [np.where(Z[i])[0] for i in core][:4], "...")
    nzrows=(~Z).sum(1)
    print("Whn per-row nnz:", nzrows)
    print("Whn rows with nnz<64:", np.where(nzrows<64)[0], "their nnz:", nzrows[nzrows<64])
    # W_ir/W_iz/W_in zero rows among core vs non-core
    noncore=np.setdiff1d(np.arange(64),core)
    print("noncore:", noncore)
    for nm in ["Wir","Wiz","Win"]:
        print(f"{nm} zero rows in noncore:", zr(b[nm][noncore]), " in core:", zr(b[nm][core]))
    # b_hr, b_hz for core vs noncore
    print("b_hr[core]:", np.round(b['bhr'][core],4))
    print("b_hz[core]:", np.round(b['bhz'][core],4))
    print("b_hr[noncore] nnz:", np.where(b['bhr'][noncore]!=0)[0], " b_hz[noncore] nnz:", np.where(b['bhz'][noncore]!=0)[0])
    # Whr/Whz nonzero rows: nnz per row, and do they touch weak cols?
    for nm in ["Whr","Whz"]:
        M=b[nm][core]
        print(f"{nm}[core] per-row nnz:", (M!=0).sum(1))
        print(f"{nm}[core] weak-col entries (abs):", np.round(np.abs(M[:,wk]).max(axis=1),4) if M[:,wk].size else None)
    # V rows on core vs weak
    print("V[:,core] col norms:", np.round(np.linalg.norm(b['V'][:,core],axis=0),3))
    print("V[:,weak] col norms:", np.round(np.linalg.norm(b['V'][:,wk],axis=0),3))
    print("V[:,noncore] col norms:", np.round(np.linalg.norm(b['V'][:,noncore],axis=0),3)[:10], "...")
    # Whn col norms on core vs noncore
    print("Whn col norms core:", np.round(np.linalg.norm(b['Whn'],axis=0)[core],3))
    print("Whn col norms noncore head:", np.round(np.sort(np.linalg.norm(b['Whn'],axis=0)[noncore])[-8:],3))
    # b_in magnitudes for core/noncore/weak
    print("b_in[core]:", np.round(b['bin_'][core],4))
    print("b_in[noncore] max abs:", np.abs(b['bin_'][noncore]).max(), " b_in[weak]:", np.round(b['bin_'][wk],4))
