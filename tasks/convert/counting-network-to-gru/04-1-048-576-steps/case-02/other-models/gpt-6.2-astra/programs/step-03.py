# WHY: Undo the power-of-two row scales using the sign coefficients and the copy/increment wires, then inspect the normalized equations.
import numpy as np
w,u,b,v,c = (W[key] for key in ('W','U','b','V','c'))
s=np.zeros(52)
aidx=np.flatnonzero(u[:,0])
s[aidx]=abs(u[aidx,0])*2
s[2]=b[2]; s[36]=b[36]; s[11]=u[11,2]; s[20]=-u[20,2]
for chain in ([11,7,48,30,47,19,50,18],[20,14,0,24,46,10,34,25],
              [4,33,12,27,21],[11,32,1],[20,13,35],[50,15,38],[34,43,51],
              [7,8,29],[14,9,17],[25,3],[18,39]):
    for src,dst in zip(chain,chain[1:]):
        s[dst]=s[src]*w[dst,src]
assert np.all(s>0)
nw=w*s[None,:]/s[:,None]; nu=u/s[:,None]; nb=b/s; nv=v*s
np.savez('/work/normalized.npz',W=nw,U=nu,b=nb,V=nv,c=c,s=s,autom=aidx)
def nz(a):
    return ' '.join(f'{i}:{a[i]:g}' for i in np.flatnonzero(a)) or '-'
print('autom:',aidx)
for i in range(52):
    print(f'{i:2}   W[{nz(nw[i])}]   U[{nz(nu[i])}]   b={nb[i]:g}   out[{nz(nv[:,i])}]')
print('c:',c)
