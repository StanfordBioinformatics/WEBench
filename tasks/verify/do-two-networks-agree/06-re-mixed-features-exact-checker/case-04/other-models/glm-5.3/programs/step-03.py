# WHY: Weight-only structural comparison (allowed): check whether B is a permuted/scaled copy of A by comparing row multisets and exact equality per layer. Also print basic stats.
import numpy as np
z=np.load('/work/_public.npz')
def rowsig(M,b):
    s=[]
    for i in range(M.shape[0]):
        r=tuple(np.round(M[i],12))+ (round(float(b[i]),12),)
        s.append(r)
    return s
for l in [1,2,3]:
    Aw,Abl=z[f'A_W{l}'],z[f'A_b{l}']
    Bw,Bbl=z[f'B_W{l}'],z[f'B_b{l}']
    print('layer',l,'shapes',Aw.shape,Bw.shape)
    sa=set(rowsig(Aw,Abl)); sb=set(rowsig(Bw,Bbl))
    print(' common rows',len(sa&sb),'A rows',len(sa),'B rows',len(sb))
    # norms
    na=np.linalg.norm(Aw,axis=1); nb=np.linalg.norm(Bw,axis=1)
    print(' row-norm sorted A[:5]',np.sort(na)[:5],'A[-5:]',np.sort(na)[-5:])
    print(' row-norm sorted B[:5]',np.sort(nb)[:5],'B[-5:]',np.sort(nb)[-5:])
    print(' bias ranges',Abl.min(),Abl.max(),Bbl.min(),Bbl.max())
Aw4=z['A_W4'];Bw4=z['B_W4']
print('W4 A',Aw4[:5][:10]); print('W4 B',Bw4[:5][:10])
print('b4',z['A_b4'],z['B_b4'])
print('W4 nnz A',np.count_nonzero(Aw4),'B',np.count_nonzero(Bw4))
