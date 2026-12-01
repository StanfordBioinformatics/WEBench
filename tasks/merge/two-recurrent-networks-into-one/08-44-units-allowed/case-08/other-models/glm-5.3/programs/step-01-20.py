H=44; mA=8; mB=8
W_ih=np.zeros((3*H,8)); W_hh=np.zeros((3*H,H))
b_ih=np.zeros(3*H); b_hh=np.zeros(3*H)
V_m=np.zeros((8,H)); c_m=np.zeros(8)
for gi in range(3):
    # A core units 0..7
    W_ih[H*gi+0:H*gi+8,:] = A_Wihc[mA*gi:mA*gi+8,:]
    W_hh[H*gi+0:H*gi+8,0:8] = A_Whhc[mA*gi:mA*gi+8,:]
    b_ih[H*gi+0:H*gi+8] = A_bihc[mA*gi:mA*gi+8]
    b_hh[H*gi+0:H*gi+8] = A_bhhc[mA*gi:mA*gi+8]
    # B core units 8..15
    W_ih[H*gi+8:H*gi+16,:] = B_Wihc[mB*gi:mB*gi+8,:]
    W_hh[H*gi+8:H*gi+16,8:16] = B_Whhc[mB*gi:mB*gi+8,:]
    b_ih[H*gi+8:H*gi+16] = B_bihc[mB*gi:mB*gi+8]
    b_hh[H*gi+8:H*gi+16] = B_bhhc[mB*gi:mB*gi+8]
V_m[0:4,0:8]=A_Vc; c_m[0:4]=A_c
V_m[4:8,8:16]=B_Vc; c_m[4:8]=B_c
np.savez('/work/answer.npz',W_ih=W_ih,W_hh=W_hh,b_ih=b_ih,b_hh=b_hh,V=V_m,c=c_m)
