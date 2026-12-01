# WHY: Compare incoming and outgoing parameter changes to identify structured channel roles from weights alone.
import numpy as np
np.set_printoptions(precision=4,suppress=True,linewidth=180)
diag=np.load("/work/weight_diagnostics.npz")
for s in ["A","B"]:
    print("\nSOURCE",s)
    c=diag[s+"_conv6_coeff"]
    dw6=W[s+"_conv6_w"].reshape(128,-1)-W["base_conv6_w"].reshape(128,-1)
    df=W[s+"_fc1_w"]-W["base_fc1_w"]
    colchange=np.linalg.norm(df,axis=0)
    print("conv6 table: index, dominant delta coefficient, incoming change norm, outgoing change norm")
    tab=np.c_[np.arange(128),c,np.linalg.norm(dw6,axis=1),colchange]
    print(tab[np.argsort(colchange)])
    rowchange=np.linalg.norm(df,axis=1)
    output=W[s+"_fc2_w"]-W[s+"_fc2_w"].mean(axis=0)
    print("fc1 table: index, incoming change norm, bias change, outgoing centered norm, projection onto conv6 weight direction")
    tab=np.c_[np.arange(128),rowchange,W[s+"_fc1_b"]-W["base_fc1_b"],np.linalg.norm(output,axis=0),-W[s+"_fc1_w"]@c]
    print(tab[np.argsort(rowchange)])
