# WHY: Export weight-only factorization state for joint neighboring-layer refinement.
# The auxiliary channel maps are offline construction variables, not inference state.
import os
os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ['OMP_NUM_THREADS']='2'
import numpy as np
code=open('/work/build_gated_quadratic.py').read()
code=code.replace("OUT={}","STATE={}\nOUT={}")
needle="print('stem',LOG['stem'],flush=True)"
ins=r'''
STATE['T1']=stem.reshape(32,3,9)
STATE['C1']=CS[0]
STATE['R1']=SM[:9,:9]
STATE['H1']=HG[1]
STATE['A1']=A.copy()
STATE['ms0']=np.zeros(3)
STATE['ms1']=mstudent.copy()
STATE['mt1']=MU[1].copy()
STATE['nt1']=np.linalg.norm(F,axis=1)
STATE['bt1']=Z['conv1_b'].copy()
STATE['p1']=OUT['stem_b'].copy()
STATE['ft1']=np.ones(9)
'''
assert needle in code
code=code.replace(needle,needle+"\n"+ins)
needle="    E=np.einsum('ois,ij->ojs',w,A,optimize=True)"
code=code.replace(needle,needle+"""
    STATE[f'T{l}']=project(w,p,ell,h,n,stride)[0]
    STATE[f'C{l}']=Cstudent.copy()
    STATE[f'H{l}']=HG[l].copy()
    STATE[f'nt{l}']=np.sqrt(np.maximum(np.diag(Gsource),EPS))
""")
needle="    mstudent=ms\n    Cstudent=feature_metric(Gsmall,mstudent,residual=(l==4))"
ins=r'''
    STATE[f'R{l}']=G.copy()
    STATE[f'A{l}']=A.copy()
    STATE[f'mt{l}']=mout.copy()
    STATE[f'ms{l}']=ms.copy()
    STATE[f'bt{l}']=pre.copy()
    STATE[f'ft{l}']=ft.copy()
    STATE[f'p{l}']=bs+np.einsum('ois,s,i->o',small,ft,mstudent)
'''
assert needle in code
code=code.replace(needle,ins+"\n"+needle)
code=code.replace("'/work/gated_quadratic.npz'","'/work/joint_initial.npz'")
code=code.replace("'/work/gated_quadratic_copy.npz'","'/work/joint_initial_copy.npz'")
code=code.replace("'/work/gated_quadratic_log.json'","'/work/joint_initial_log.json'")
code+="\nnp.savez('/work/joint_weight_state.npz',**STATE)\n"
open('/work/export_joint_state.py','w').write(code)
exec(compile(code,'/work/export_joint_state.py','exec'),{})
print('Exported joint coefficient state; no network evaluations performed.')
