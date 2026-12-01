# WHY: Improve the parameter-only construction using recovered affine gauges and exact contracted readout coefficients.
from pathlib import Path
p=Path("/work/build_front.py");s=p.read_text()
s=s.replace('''    imp[2]=np.einsum("o,oihw->i",imp[3],B*B)''',
'''    contracted=np.einsum("ko,oihw->kihw",F,B)
    imp[2]=np.sum(contracted*contracted,axis=(0,2,3))''')
s=s.replace('''    Dprev=np.eye(3);mnprev=np.zeros(3);morigprev=np.zeros(3)''',
'''    rgb=np.linalg.lstsq(w["t2_b1_w"].sum((2,3)),-w["t2_b1_b"],rcond=None)[0]
    Dprev=np.eye(3);mnprev=rgb.copy();morigprev=rgb.copy()
    aux["input_center"]=rgb''')
s=s.replace('''        A,_,retention=collapse_pool(A,l==1,Cnew)
        An,bn,D,mn,err,sel=compress''',
'''        old_sum=A.sum((2,3))
        A,_,retention=collapse_pool(A,l==1,Cnew)
        b=b+(old_sum-A.sum((2,3)))@mnprev
        An,bn,D,mn,err,sel=compress''')
for name in ["front.npz","front_aux.npz"]:
    Path("/work/"+name).rename("/work/v2_"+name)
p.write_text(s)
exec(compile(s,str(p),"exec"),{"__name__":"__main__"})
