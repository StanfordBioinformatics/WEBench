# WHY: Piece A of design2.py: load the accumulated second moments from design_state.npz, normalize them by the sample count N = Sxx[45,45] (fixing the scaling bug), and compute per-tap means/variances of the camera taps, photo taps and blurred-photo taps. Pure statistics; no network run.
pieceA = r'''
import numpy as np
st = np.load('/work/design_state.npz')
Sxx = st['Sxx']; Sxz = st['Sxz']; Szz = st['Szz']; Sxzb = st['Sxzb']; Szbzb = st['Szbzb']
C_ls = st['C_ls']; C_ana = st['C_ana']
N = Sxx[45,45]
Sxxn = Sxx/N; Sxzn = Sxz/N; Szzn = Szz/N; Sxzbn = Sxzb/N; Szbzbn = Szbzb/N
EX = Sxxn[:45,45].copy()
EZ = Sxzn[45,:].copy()
EZb = Sxzbn[45,:].copy()
SigmaX = Sxxn[:45,:45] - np.outer(EX,EX)
varZ = np.clip(np.diag(Szzn) - EZ**2, 1e-9, None)
varZb = np.clip(np.diag(Szbzbn) - EZb**2, 1e-9, None)
print('N =', N)
print('EX[:3]', EX[:3].round(4), 'EZ[:3]', EZ[:3].round(4), 'EZb[:3]', EZb[:3].round(4))
print('varZ[:3]', varZ[:3].round(4), 'varZb[:3]', varZb[:3].round(4))
print('C_ls const col max', np.abs(C_ls[:,45]).max(), 'C_ana const col max', np.abs(C_ana[:,45]).max())
'''
open('/work/design2.py','w').write(pieceA)
s = open('/work/design2.py').read()
compile(s,'design2.py','exec')
print('pieceA OK, len', len(s))
