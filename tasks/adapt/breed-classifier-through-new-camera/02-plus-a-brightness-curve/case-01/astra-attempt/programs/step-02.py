# WHY: Analyze only the camera equations and weight sums, without computing network activations.
import numpy as np
from scipy.integrate import quad

D = np.load("/work/source_arrays.npz")
M = D["cam_gain"][0] * D["cam_mix"]
gamma = D["cam_gamma"]
row = M.sum(axis=1)
lo, hi = (1-row)/2, (1+row)/2
print("gain times mix:\n", M)
print("condition number:", np.linalg.cond(M))
print("u ranges:", np.stack([lo,hi],axis=1))

records = {}
for i, g in enumerate(gamma):
    L, H = lo[i], hi[i]
    tL, tH = 2*(2*L)**g-2, 2*(2*H)**g-2
    def inv(t):
        return 2*((1+t/2)**(1/g)-1)
    a = (4*(H-L))/(tH-tL)
    contact = 2*((a*g)**(g/(1-g))-1)
    chord_b = 4*L-2-a*tL
    gap = a*contact+chord_b-inv(contact)
    minimax_b = chord_b-gap/2

    def moment(k):
        return (H**(k+1)-L**(k+1))/((k+1)*(H-L))
    C = 2**(g+1)
    mt = C*moment(g)-2
    vt = C*C*(moment(2*g)-moment(g)**2)
    cov = C*(4*moment(g+1)-2*moment(g))
    a_moment = cov/vt
    b_moment = -a_moment*mt
    print("\nchannel", i, "camera standardized range", (tL,tH))
    for name, aa, bb in [
        ("midgrey tangent", 1/g, 0.0),
        ("uniform-error minimax", a, minimax_b),
        ("uniform-u moment projection", a_moment, b_moment)
    ]:
        def err(u):
            return aa*(2*(2*u)**g-2)+bb-(4*u-2)
        mse = quad(lambda u: err(u)**2, L,H,epsabs=1e-13)[0]/(H-L)
        mean = quad(err,L,H,epsabs=1e-13)[0]/(H-L)
        crit_u = 0.5*(1/(aa*g))**(1/(g-1))
        extrema = [err(L),err(H)]
        if L <= crit_u <= H:
            extrema.append(err(crit_u))
        print(name, "a,b:", (aa,bb), "error range:", (min(extrema),max(extrema)),
              "RMS:", np.sqrt(mse), "mean:", mean)
        records.setdefault(name, []).append((aa,bb))
print("\nDC sums of conv1 filters (RGB):\n", D["conv1_w"].sum(axis=(2,3)))
for name, coeff in records.items():
    coeff=np.asarray(coeff)
    B=np.linalg.solve(M,np.diag(coeff[:,0]))
    c=np.linalg.solve(M,coeff[:,1])
    print("\n", name, "\nRGB standardized inverse matrix:\n", B, "\noffset:", c)
np.savez("/work/camera_analysis.npz", M=M, gamma=gamma, lo=lo, hi=hi,
         minimax=np.asarray(records["uniform-error minimax"]),
         moment=np.asarray(records["uniform-u moment projection"]))
