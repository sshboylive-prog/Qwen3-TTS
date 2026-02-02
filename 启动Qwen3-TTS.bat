@echo off

REM 切换到脚本所在目录
cd /d "%~dp0"

REM 运行PowerShell脚本
powershell -ExecutionPolicy Bypass -File .\run_tts.ps1

REM 保持窗口打开
pause