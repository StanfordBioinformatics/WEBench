# WHY: The 48 noncore units form an autonomous input-driven subsystem (a reservoir) with constant
# gates. To know if it can be reduced, I quantify: (a) entry magnitudes (saturation of tanh),
# (b) linear stability bound of the reservoir (spectral radius of diag(z)+diag((1-z)r)Wnn, an
# upper bound on the Jacobian since sech^2<=1), (c) how strongly the core reads the reservoir,
# (d) whether entries are "nice numbers" hinting at a planted construction.
import numpy as np

names = ["A_W_ih","A_W_hh","A_b_ih","A_b_hh","A_V","A_c",
         "B_W_ih","B_W_hh","B_b_ih","B_b_hh","B_V","B_c"]
frame = globals()['W']
D = {n: np.asarray(frame[n], dtype=np.float64) for n in names}

for src in ['A','B']:
    Wih=D[f'{src}_W_ih']; Whh=D[f'{src}_W_hh']; bih=D[f'{src}_b_ih']; bhh=D[f'{src}_b_hh']
    H=64
    core = np.where(np.linalg.norm(Whh[:H],axis=1)>0)[0]
    non = np.setdiff1d(np.arange(64), core)
    z = bih[H:2*H][non]+bhh[H:2*H][non]; r = bih[:H][non]+bhh[:H][non]
    Wnn = Whh[2*H:][np.ix_(non,non)]
    M = np.diag(1/(1+np.exp(-z))) + np.diag((1/(1+np.exp(-z)))*(1/(1+np.exp(-r)))) @ Wnn
    ev = np.linalg.eigvals(M)
    print("="*30, src)
    print("reservoir linear-bound spectral radius: %.4f" % max(abs(ev)))
    print("top |eig|:", np.round(np.sort(abs(ev))[::-1][:10],3))
    print("leak z: min %.3f max %.3f ; r: min %.3f max %.3f" % (
        1/(1+np.exp(-z)).min() if False else 1/(1+np.exp(-z)).min(),
        1/(1+np.exp(-z)).max(), 1/(1+np.exp(-r)).min(), 1/(1+np.exp(-r)).max()))
    rn = np.linalg.norm(Wnn,axis=1)
    print("Wnn row norms: min %.2f med %.2f max %.2f" % (rn.min(), np.median(rn), rn.max()))
    print("|Wnn| percentiles:", np.round(np.percentile(np.abs(Wnn),[1,25,50,75,99]),3))
    print("|Win_n| percentiles:", np.round(np.percentile(np.abs(Wih[2*H:][non]),[1,25,50,75,99]),3))
    print("|b_in_n|: min %.3f med %.3f max %.3f" % (np.abs(bih[2*H:][non]).min(), np.median(np.abs(bih[2*H:][non])), np.abs(bih[2*H:][non]).max()))
    print("|b_hn_n|: min %.3f med %.3f max %.3f" % (np.abs(bhh[2*H:][non]).min(), np.median(np.abs(bhh[2*H:][non])), np.abs(bhh[2*H:][non]).max()))
    Vn = D[f'{src}_V'][:,non]
    print("Vn col norms sorted:", np.round(np.sort(np.linalg.norm(Vn,axis=0))[::-1][:10],3), " min", np.round(np.sort(np.linalg.norm(Vn,axis=0))[:5],4))
    Vc = D[f'{src}_V'][:,core]
    print("Vc col norms: min %.3f max %.3f" % (np.linalg.norm(Vc,axis=0).min(), np.linalg.norm(Vc,axis=0).max()))
    for nm, Mx in [("Wrn",Whh[:H][np.ix_(core,non)]),("Wzn",Whh[H:2*H][np.ix_(core,non)]),
                   ("Wcn",Whh[2*H:][np.ix_(core,non)])]:
        rr = np.linalg.norm(Mx,axis=1)
        print(nm, "row norms: min %.2f med %.2f max %.2f" % (rr.min(), np.median(rr), rr.max()))
    # core recurrent block
    Wcc = Whh[2*H:][np.ix_(core,core)]
    evc = np.linalg.eigvals(np.diag(1/(1+np.exp(-(bih[H:2*H][core]+bhh[H:2*H][core])))) + Wcc)
    print("core linear-bound |eig| top:", np.round(np.sort(abs(evc))[::-1][:8],3))
    # nice numbers?
    print("sample Wnn entries:", np.round(Wnn[0,:6],4).tolist())
    print("sample Win_n entries:", np.round(Wih[2*H:][non][0,:6],4).tolist())
    print("sample Vn row0:", np.round(Vn[0,:6],4).tolist())
