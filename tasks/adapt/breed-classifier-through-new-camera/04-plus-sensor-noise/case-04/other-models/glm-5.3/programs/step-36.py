# WHY: Run design2.py to build the corrected candidate set (cand2_*). Pure weight algebra; no network run.
import subprocess
r = subprocess.run(['python3','/work/design2.py'], capture_output=True, text=True)
print(r.stdout)
print('STDERR:', r.stderr[-1200:])
