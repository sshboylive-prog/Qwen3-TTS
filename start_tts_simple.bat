@echo off
cd /d "%~dp0"
powershell -ExecutionPolicy Bypass -File run_tts.ps1
pause