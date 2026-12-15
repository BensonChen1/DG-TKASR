"""Apply a guarded, reversible optional disk-calibration switch to reporting.py.
Run from MAD-ViT repo root: python enable_calibration_disk.py
"""
from pathlib import Path
import shutil

root = Path(__file__).resolve().parent
reporting = root / 'madvit_stagewise' / 'reporting.py'
addon = root / 'madvit_stagewise' / 'calibration_disk.py'
if not reporting.is_file() or not addon.is_file():
    raise SystemExit('Place this installer at the MAD-ViT root and calibration_disk.py in madvit_stagewise/')
source = reporting.read_text(encoding='utf-8')
needle = 'def normal_calibrate(args):\n'
code = (
    'def normal_calibrate(args):\n'
    '    if os.environ.get("MADVIT_DISK_CALIB", "0") == "1":\n'
    '        from .calibration_disk import normal_calibrate_disk\n'
    '        return normal_calibrate_disk(args)\n'
)
if 'MADVIT_DISK_CALIB' in source:
    print('Disk calibration switch already present; no change')
elif source.count(needle) != 1:
    raise SystemExit('Unsupported reporting.py: cannot uniquely locate normal_calibrate')
else:
    backup = reporting.with_suffix('.py.before_disk_calib.bak')
    if backup.exists():
        raise SystemExit(f'Existing backup found: {backup}. Refusing to overwrite it.')
    shutil.copy2(reporting, backup)
    reporting.write_text(source.replace(needle, code, 1), encoding='utf-8')
    print('Installed disk calibration switch; original reporting.py saved at', backup)
print('Enabled only when MADVIT_DISK_CALIB=1; default Drone-Anomaly behavior unchanged.')
