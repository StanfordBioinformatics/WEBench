# WHY: Compute each output unit's input-space gradient (linearised backprop through the
# conv trunk, attention pooling approximated as uniform average, relus as identity).
# This is a pure weight computation; the resulting 3x64x64 "preferred input pattern"
# per unit reveals colour/texture biases we can match to breed appearance.
import numpy as np
from scipy.sparse import coo_matrix, csr_matrix

def g(n): return np.array(W[n])

def conv_matrix(weight, C_in, H_in, W_in, kh, kw, stride, pad, dil=1, groups=1):
    C_out = weight.shape[0]; C_in_g = C_in//groups; C_out_g = C_out//groups
    ph, pw = pad
    H_out = (H_in + 2*ph - dil*(kh-1) - 1)//stride + 1
    W_out = (W_in + 2*pw - dil*(kw-1) - 1)//stride + 1
    rows=[]; cols=[]; data=[]
    all_cin = np.arange(C_in_g)
    for i in range(H_out):
        for j in range(W_out):
            base = (i*W_out + j)*C_out
            for ki in range(kh):
                y = i*stride - ph + ki*dil
                if y<0 or y>=H_in: continue
                for kj in range(kw):
                    x = j*stride - pw + kj*dil
                    if x<0 or x>=W_in: continue
                    cbase = (y*W_in + x)*C_in
                    for grp in range(groups):
                        cos = np.arange(grp*C_out_g,(grp+1)*C_out_g)
                        cis = cbase + grp*C_in_g + all_cin
                        blk = weight[grp*C_out_g:(grp+1)*C_out_g, :, ki, kj]
                        rows.append(np.repeat(base + cos, C_in_g))
                        cols.append(np.tile(cis, C_out_g))
                        data.append(blk.reshape(-1))
    A = coo_matrix((np.concatenate(data), (np.concatenate(rows), np.concatenate(cols))),
                   shape=(H_out*W_out*C_out, H_in*W_in*C_in)).tocsr()
    return A, (C_out,H_out,W_out)

# layers
A1,o1 = conv_matrix(g('conv1_w'), 3,64,64, 3,5, 2,(1,2))
A2,o2 = conv_matrix(g('conv2_w'), 32,32,32, 5,3, 2,(2,1))
A3,o3 = conv_matrix(g('conv3_w'), 64,16,16, 3,3, 1,(2,2), dil=2)
A4,o4 = conv_matrix(g('conv4_w'), 96,8,8, 3,3, 1,(1,1), groups=4)
A5,o5 = conv_matrix(g('conv5_w'), 96,8,8, 1,7, 1,(0,3))
A6,o6 = conv_matrix(g('conv6_w'), 128,8,8, 7,1, 1,(3,0))
print("shapes", o1,o2,o3,o4,o5,o6)

fc1_w=g('fc1_w'); fc2_w=g('fc2_w'); fc2_b=g('fc2_b'); fc1_b=g('fc1_b')
# grad wrt g (12,128)
grad_g = fc2_w @ fc1_w.T          # (12,128)
# attention: dg/df_p ~ (1/64) I  -> grad wrt f uniform
grad_f = np.tile(grad_g/64.0, 64) # (12, 8192)
# backprop convs
gy5 = (A6.T @ grad_f.T).T
gx4 = (A5.T @ gy5.T).T
gx4in = gx4 + (A4.T @ gx4.T).T    # residual
# avg pool 2x2 backward (16x16 -> 8x8)
B = gx4in.shape[0]
gx4in3 = gx4in.reshape(B,96,8,8)
gpre = np.zeros((B,96,16,16))
gpre[:,:, 0::2,0::2]=gx4in3/4; gpre[:,:,1::2,0::2]=gx4in3/4
gpre[:,:,0::2,1::2]=gx4in3/4; gpre[:,:,1::2,1::2]=gx4in3/4
gc2 = (A3.T @ gpre.reshape(B,-1).T).T
gc1 = (A2.T @ gc2.T).T
gx  = (A1.T @ gc1.T).T
np.save('/work/gx.npy', gx)
print("gx", gx.shape, np.abs(gx).max())

# summaries
G = gx.reshape(12,3,64,64)
lum = G.mean(axis=1)                       # luminance pattern
chan_mean = G.mean(axis=(2,3))             # [12,3] mean channel gradient
# color opponent axes in x-space: x=(p/255-0.5)/0.25
for u in range(12):
    r,gg,b = chan_mean[u]
    print(f"unit {u}: chanmean R={r:+.3e} G={gg:+.3e} B={b:+.3e}  lum={lum[u].sum():+.3e} stdSpatial={lum[u].std():.3e} gnorm={np.linalg.norm(G[u]):.3e}")
