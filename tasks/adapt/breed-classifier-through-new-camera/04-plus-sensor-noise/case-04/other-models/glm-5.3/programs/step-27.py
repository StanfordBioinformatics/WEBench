# WHY: Run design.py: simulate photos from the stated prior through the exact camera spec, accumulate second moments, derive the MMSE restoration C_ls and analytic inverse C_ana, and build the pre-declared candidate grid (lambda x mode) by pure weight algebra. No network is run and no behavior is fitted.
import subprocess
r = subprocess.run(['python3','/work/design.py'], capture_output=True, text=True)
print(r.stdout)
print('STDERR:', r.stderr[-2000:])
