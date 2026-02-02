@echo off

REM 进入项目目录
cd /d "D:\AI2\Qwen3-TTS-WebUI"

REM 激活虚拟环境
call conda activate TraeAI-4

REM 启动 Qwen3-TTS Web UI
qwen-tts-demo Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --ip 127.0.0.1 --port 8000 --no-flash-attn

REM 保持窗口打开
pause