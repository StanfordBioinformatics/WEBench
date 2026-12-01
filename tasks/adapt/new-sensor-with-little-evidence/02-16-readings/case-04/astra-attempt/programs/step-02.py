# WHY: Derive pairwise sensor estimates from covariance alone and inspect weight-space sensitivity; no outputs or activations are computed.
import numpy as np
D = np.load("/work/source_arrays.npz")
T = np.load("/work/evidence_stats.npz")
C, S, m = T["C"], T["S"], T["m"]
planes = D["planes"].astype(int)
mu = D["mu"]
B = D["W1"] @ D["P"]
for b, ij in enumerate(planes):
    c = C[np.ix_(ij,ij)]
    s = S[np.ix_(ij,ij)]
    ec, uc = np.linalg.eigh(c)
    es, us = np.linalg.eigh(s)
    ac = np.arctan2(uc[1,-1], uc[0,-1])
    a_s = np.arctan2(us[1,-1], us[0,-1])
    th = (a_s-ac+np.pi/2) % np.pi - np.pi/2
    R = np.array([[np.cos(th),-np.sin(th)],[np.sin(th),np.cos(th)]])
    g = np.sqrt(np.trace(np.linalg.solve(R@c@R.T,s))/2)
    bet = m[ij]-g*R@mu[ij]
    print("pair", b, ij, "source eig", ec, "deploy eig", es)
    print(" angle deg", np.degrees(th), "gain", g, "offset", bet)
    print(" first-layer raw sensitivity along pair eigenvectors", np.linalg.norm(B[:,ij]@uc,axis=0))
print("first-layer bias norm:", np.linalg.norm(D["b1"]))
print("second-layer bias norm:", np.linalg.norm(D["b2"]))
print("output biases:", D["b3"])
print("source full correlation:\n", C/np.sqrt(np.diag(C)[:,None]*np.diag(C)[None,:]))
