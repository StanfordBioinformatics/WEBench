# WHY: Build a probe candidate that copies 12 chosen input pixels (covering all conv1 tap positions u1=0..2, v1=0..3) through the exact architecture to the 12 logits. One EXECUTE run will confirm input-space convention (x vs v), conv1 window/padding/stride conventions, and downstream routing, before I invest in the inverse-camera design.
import numpy as np
d = np.load('/work/_public.npz')
W = {k: np.zeros(shape) for k, shape in [
 ('conv1_w',(32,3,3,5)),('conv1_b',(32,)),('conv2_w',(64,32,5,3)),('conv2_b',(64,)),
 ('conv3_w',(96,64,3,3)),('conv3_b',(96,)),('conv4_w',(96,24,3,3)),('conv4_b',(96,)),
 ('conv5_w',(128,96,1,7)),('conv5_b',(128,)),('conv6_w',(128,128,7,1)),('conv6_b',(128,)),
 ('attn_q',(128,)),('fc1_w',(128,128)),('fc1_b',(128,)),('fc2_w',(12,128)),('fc2_b',(12,))]}
W['fc1_w'] = np.eye(128)
combos = [(u1,v1) for v1 in range(4) for u1 in range(3)]   # 12 (u1,v1) tap combos
s_list = [8,10,12,14]
pix = []
for o,(u1,v1) in enumerate(combos):
    s_o = s_list[o//3]
    W['conv1_w'][o,0,u1,v1] = 1.0          # reads x[0, 2r+u1-1, 2s+v1-2]
    W['conv2_w'][o,o,2,1] = 1.0            # picks conv1out_o at (2i, 2j) -> (r=16, s=s_o) at i=8, j=s_o/2
    W['conv3_w'][o,o,1,1] = 1.0           # identity (dilation 2, tap (1,1))
    W['conv5_w'][o,o,0,3] = 1.0           # identity
    W['conv6_w'][o,o,3,0] = 1.0           # identity
    W['fc2_w'][o,o] = 1.0
    row = 2*16 + u1 - 1; col = 2*s_o + v1 - 2
    pix.append((row, col, 1.0 + o))
x = np.zeros((1,3,64,64))
for (r,c,val) in pix: x[0,0,r,c] = val
print('pixels (row,col,xval):', pix)
print('expected logits if input is x-space:', [round(v/64.0,6) for (_,_,v) in pix])
print('expected logits if input were treated as v:', [round(((v-0.5)/0.25)/64.0,6) for (_,_,v) in pix])
np.savez('/work/probe.npz', **{k: np.asarray(v, dtype=np.float64) for k,v in W.items()})
np.save('/work/probe_in.npy', x.astype(np.float64))
print('probe saved; distinct pixels:', len(set((r,c) for r,c,_ in pix)))
