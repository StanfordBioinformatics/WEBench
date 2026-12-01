# WHY: Pure weight computation: pull each output unit's fc2 row back through fc1, attention and
# the conv trunk (linearised) to input space (already done for direct path). Now additionally:
# (a) compare spatial-frequency spectra and color structure of the per-unit input patterns,
# (b) compute the u1-u2 difference pattern and u6-u8 difference pattern to interpret what
# discriminative features each pair reads.
import numpy as np
gx = np.load('/work/gx.npy')  # (12,12288) linearised input gradients
G = gx.reshape(12,3,64,64)

def spec(g):
    # g: [3,64,64] pattern
    P = np.zeros((3,4))
    for c in range(3):
        F = np.abs(np.fft.fft2(g[c]))
        F = np.fft.fftshift(F)
        cy,cx = 32,32
        yy,xx = np.mgrid[0:64,0:64]
        r = np.sqrt((yy-32)**2+(xx-32)**2)
        bands = [(0,3),(3,8),(8,16),(16,32)]
        for i,(lo,hi) in enumerate(bands):
            P[c,i] = F[(r>=lo)&(r<hi)].mean()
    return P

print("unit | freq-band power (low->high) per channel R,G,B | chan mean R,G,B")
for u in range(12):
    P = spec(G[u])
    cm = G[u].mean(axis=(1,2))
    print(f"u{u:2d} | "+" ".join(f"{P[0,i]:.2e}" for i in range(4))+" | "+" ".join(f"{P[1,i]:.2e}" for i in range(4))+" | "+" ".join(f"{P[2,i]:.2e}" for i in range(4)))
    print(f"     | chanmean R={cm[0]:+.2e} G={cm[1]:+.2e} B={cm[2]:+.2e}  |R-B={cm[0]-cm[2]:+.2e}")

# difference patterns
for (a,b) in [(1,2),(6,8),(9,10),(9,11),(10,11),(1,7),(2,7)]:
    d = G[a]-G[b]
    cm = d.mean(axis=(1,2))
    P = spec(d)
    print(f"u{a}-u{b}: chanmean R={cm[0]:+.2e} G={cm[1]:+.2e} B={cm[2]:+.2e}; bandpower low {P[0,0]:.2e}/{P[1,0]:.2e}/{P[2,0]:.2e} high {P[0,3]:.2e}/{P[1,3]:.2e}/{P[2,3]:.2e}")

# Also: spatial location of gradient energy (top/bottom, center)
print("\nunit | gradient energy by quadrant (TL TR BL BR) and center-vs-edge")
for u in range(12):
    g = G[u].mean(axis=0)  # luminance pattern
    E = g**2
    q = [E[:32,:32].sum(), E[:32,32:].sum(), E[32:,:32].sum(), E[32:,32:].sum()]
    q = np.array(q)/E.sum()
    yy,xx=np.mgrid[0:64,0:64]
    r=np.sqrt((yy-32)**2+(xx-32)**2)
    ce = E[r<16].sum()/E.sum()
    print(f"u{u:2d}: q={[f'{v:.2f}' for v in q]} center={ce:.2f}")
