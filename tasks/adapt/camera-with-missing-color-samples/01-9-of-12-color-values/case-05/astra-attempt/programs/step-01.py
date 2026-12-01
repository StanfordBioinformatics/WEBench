# WHY: Inspect supplied camera responses and weight-only statistics to design an analytic first-layer adaptation.
import numpy as np
print("arrays", list(W.keys()))
R = np.asarray(W["cam_resp"])
print("cam_resp:\n", R)
for a in range(2):
    for b in range(2):
        u, s, vt = np.linalg.svd(R[a,b])
        print("site", (a,b), "singular values", s, "right singular vectors\n", vt)
K = np.asarray(W["conv1_w"])
print("conv1 range", K.min(), K.max(), "norm", np.linalg.norm(K))
T = K.transpose(0,2,3,1).reshape(96,4,3)
print("colour Gram\n", np.einsum('opc,opd->cd',T,T))
print("site Gram\n", np.einsum('opc,oqc->pq',T,T))
print("bn1 mean range", W["bn1_mean"].min(), W["bn1_mean"].max())
print("bn1 var range", W["bn1_var"].min(), W["bn1_var"].max())
np.savez("/work/source.npz", **{k:np.array(v) for k,v in W.items() if k != "cam_resp"})
np.save("/work/cam_resp.npy", R)
