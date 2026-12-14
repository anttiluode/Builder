@echo off
cd /d "%~dp0"
where python3.13 >nul 2>nul
if errorlevel 1 (
  python server.py --qwen
) else (
  python3.13 server.py --qwen
)
if errorlevel 1 pause
