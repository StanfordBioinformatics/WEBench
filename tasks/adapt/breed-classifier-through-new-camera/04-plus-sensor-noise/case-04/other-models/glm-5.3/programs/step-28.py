# WHY: Fix the taps row-count bug (taps_of returns 46 rows including the constant; targets must be truncated to 45), then re-run design.py.
src = open('/work/design.py').read()
old = "X=taps_of((y-0.5)/0.25); Z=taps_of((p-0.5)/0.25); Zb=taps_of((b-0.5)/0.25)"
new = "X=taps_of((y-0.5)/0.25); Z=taps_of((p-0.5)/0.25)[:45]; Zb=taps_of((b-0.5)/0.25)[:45]"
assert src.count(old)==1
src = src.replace(old,new)
open('/work/design.py','w').write(src)
compile(src,'design.py','exec')
import subprocess
r = subprocess.run(['python3','/work/design.py'], capture_output=True, text=True)
print(r.stdout)
print('STDERR:', r.stderr[-1500:])
