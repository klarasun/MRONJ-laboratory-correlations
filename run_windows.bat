@echo off
REM Reproduction of the analyses. Run from this folder (a short path such as C:\MRONJ avoids the Windows 260-character path limit).
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (set PY=.venv\Scripts\python.exe) else (set PY=python)
%PY% scripts\run_all.py ^
  --code code ^
  --workbook "data\De-identified clinical and laboratory dataset of surgically treated MRONJ patients.xlsx" ^
  --reference-results reference\uploaded_results ^
  --reference-internal reference\internal_results ^
  --out run_output ^
  --confirm-one-row-per-patient ^
  --font Arial
echo exit code: %ERRORLEVEL%
pause
