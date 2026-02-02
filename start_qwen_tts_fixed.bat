@echo off

REM 进入项目目录
cd /d "D:\AI2\Qwen3-TTS-WebUI"

REM 直接启动 Qwen3-TTS Web UI（假设环境已正确配置）
qwen-tts-demo Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --ip 127.0.0.1 --port 8000 --no-flash-attn

REM 保持窗口打开
pause