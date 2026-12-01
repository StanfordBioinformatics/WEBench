# WHY: Compute frequency-domain products of convolution weights, not responses to any image.
import numpy as np
A = np.asarray(W["fc1_w"])
d = np.asarray(W["fc2_w"][1] - W["fc2_w"][0])
def symbol(name, wy, wx, dilation=1, groups=1):
    K = np.asarray(W[name])
    kh, kw = K.shape[-2:]
    yy = (np.arange(kh) - (kh-1)/2) * dilation
    xx = (np.arange(kw) - (kw-1)/2) * dilation
    phase = np.exp(1j*(wy*yy[:,None] + wx*xx[None,:]))
    M = np.einsum("oiyx,yx->oi", K, phase)
    if groups == 1:
        return M
    outc, inc = M.shape
    full = np.zeros((outc, inc*groups), dtype=np.complex128)
    for g in range(groups):
        sl = slice(g*outc//groups, (g+1)*outc//groups)
        full[sl, g*inc:(g+1)*inc] = M[sl]
    return full
colour_basis = np.array([[1,1,1],[1,-1,0],[1,1,-2]],dtype=float).T
colour_basis /= np.linalg.norm(colour_basis,axis=0)
energies = np.zeros((128,3))
low_energies = np.zeros((128,3))
for wy in np.linspace(-np.pi, np.pi, 17, endpoint=False):
    for wx in np.linspace(-np.pi, np.pi, 17, endpoint=False):
        P = symbol("conv1_w",wy,wx) @ colour_basis
        P = symbol("conv2_w",2*wy,2*wx) @ P
        P = symbol("conv3_w",4*wy,4*wx,dilation=2) @ P
        # A scalar pooling factor affects all head rows equally at each frequency.
        pool = np.cos(2*wy)*np.cos(2*wx)
        P *= pool
        P = (np.eye(96)+symbol("conv4_w",8*wy,8*wx,groups=4)) @ P
        P = symbol("conv5_w",8*wy,8*wx) @ P
        P = symbol("conv6_w",8*wy,8*wx) @ P
        Q = A @ P
        E = np.abs(Q)**2
        energies += E
        if abs(wy)<np.pi/3 and abs(wx)<np.pi/3:
            low_energies += E
ratio = energies[:,1:].sum(axis=1)/energies.sum(axis=1)
lowratio = low_energies[:,1:].sum(axis=1)/low_energies.sum(axis=1)
print("chromatic energy fractions: row, full spectrum, low frequency")
for i in [2,90,92,23,4,67,76,66,102,82,113,18,65,95,119]:
    print(i, round(float(ratio[i]),4), round(float(lowratio[i]),4))
print("dog-row fraction quantiles", np.quantile(ratio[d>0],[0,.1,.25,.5,.75,.9,1]))
print("cat-row fraction quantiles", np.quantile(ratio[d<0],[0,.1,.25,.5,.75,.9,1]))
print("least chromatic dog rows", [(int(i),round(float(ratio[i]),4)) for i in
      np.flatnonzero(d>0)[np.argsort(ratio[d>0])[:15]]])
np.savez("/work/weight_spectra.npz", energies=energies, low_energies=low_energies)
