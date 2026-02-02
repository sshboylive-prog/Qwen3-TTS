# coding=utf-8
# Copyright 2026 The Alibaba Qwen team.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
A gradio demo for Qwen3 TTS models.
"""

import argparse
import os
import tempfile
from dataclasses import asdict
from typing import Any, Dict, List, Optional, Tuple

import gradio as gr
import numpy as np
import torch

from .. import Qwen3TTSModel, VoiceClonePromptItem


def _title_case_display(s: str) -> str:
    s = (s or "").strip()
    s = s.replace("_", " ")
    return " ".join([w[:1].upper() + w[1:] if w else "" for w in s.split()])


def _build_choices_and_map(items: Optional[List[str]]) -> Tuple[List[str], Dict[str, str]]:
    if not items:
        return [], {}
    display = [_title_case_display(x) for x in items]
    mapping = {d: r for d, r in zip(display, items)}
    return display, mapping


def _dtype_from_str(s: str) -> torch.dtype:
    s = (s or "").strip().lower()
    if s in ("bf16", "bfloat16"):
        return torch.bfloat16
    if s in ("fp16", "float16", "half"):
        return torch.float16
    if s in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported torch dtype: {s}. Use bfloat16/float16/float32.")


def _maybe(v):
    return v if v is not None else gr.update()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="qwen-tts-demo",
        description=(
            "Launch a Gradio demo for Qwen3 TTS models (CustomVoice / VoiceDesign / Base).\n\n"
            "Examples:\n"
            "  qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice\n"
            "  qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign --port 8000 --ip 127.0.0.01\n"
            "  qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-Base --device cuda:0\n"
            "  qwen-tts-demo Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --dtype bfloat16 --no-flash-attn\n"
        ),
        formatter_class=argparse.RawTextHelpFormatter,
        add_help=True,
    )

    # Positional checkpoint (also supports -c/--checkpoint) for model 1
    parser.add_argument(
        "checkpoint_pos",
        nargs="?",
        default=None,
        help="Model 1 checkpoint path or HuggingFace repo id (positional).",
    )
    parser.add_argument(
        "-c",
        "--checkpoint",
        default=None,
        help="Model 1 checkpoint path or HuggingFace repo id (optional if positional is provided).",
    )
    
    # Model 2 checkpoint
    parser.add_argument(
        "-c2",
        "--checkpoint2",
        default=None,
        help="Model 2 checkpoint path or HuggingFace repo id (optional).",
    )

    # Model loading / from_pretrained args
    parser.add_argument(
        "--device",
        default="cuda:0",
        help="Device for device_map, e.g. cpu, cuda, cuda:0 (default: cuda:0).",
    )
    parser.add_argument(
        "--dtype",
        default="bfloat16",
        choices=["bfloat16", "bf16", "float16", "fp16", "float32", "fp32"],
        help="Torch dtype for loading the model (default: bfloat16).",
    )
    parser.add_argument(
        "--flash-attn/--no-flash-attn",
        dest="flash_attn",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Enable FlashAttention-2 (default: enabled).",
    )

    # Gradio server args
    parser.add_argument(
        "--ip",
        default="0.0.0.0",
        help="Server bind IP for Gradio (default: 0.0.0.0).",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Server port for Gradio (default: 8000).",
    )
    parser.add_argument(
        "--share/--no-share",
        dest="share",
        default=False,
        action=argparse.BooleanOptionalAction,
        help="Whether to create a public Gradio link (default: disabled).",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=16,
        help="Gradio queue concurrency (default: 16).",
    )

    # HTTPS args
    parser.add_argument(
        "--ssl-certfile",
        default=None,
        help="Path to SSL certificate file for HTTPS (optional).",
    )
    parser.add_argument(
        "--ssl-keyfile",
        default=None,
        help="Path to SSL key file for HTTPS (optional).",
    )
    parser.add_argument(
        "--ssl-verify/--no-ssl-verify",
        dest="ssl_verify",
        default=True,
        action=argparse.BooleanOptionalAction,
        help="Whether to verify SSL certificate (default: enabled).",
    )

    # Optional generation args
    parser.add_argument("--max-new-tokens", type=int, default=None, help="Max new tokens for generation (optional).")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature (optional).")
    parser.add_argument("--top-k", type=int, default=None, help="Top-k sampling (optional).")
    parser.add_argument("--top-p", type=float, default=None, help="Top-p sampling (optional).")
    parser.add_argument("--repetition-penalty", type=float, default=None, help="Repetition penalty (optional).")
    parser.add_argument("--subtalker-top-k", type=int, default=None, help="Subtalker top-k (optional, only for tokenizer v2).")
    parser.add_argument("--subtalker-top-p", type=float, default=None, help="Subtalker top-p (optional, only for tokenizer v2).")
    parser.add_argument(
        "--subtalker-temperature", type=float, default=None, help="Subtalker temperature (optional, only for tokenizer v2)."
    )

    return parser


def _resolve_checkpoint(args: argparse.Namespace) -> str:
    ckpt = args.checkpoint or args.checkpoint_pos
    if not ckpt:
        raise SystemExit(0)  # main() prints help
    return ckpt


def _collect_gen_kwargs(args: argparse.Namespace) -> Dict[str, Any]:
    mapping = {
        "max_new_tokens": args.max_new_tokens,
        "temperature": args.temperature,
        "top_k": args.top_k,
        "top_p": args.top_p,
        "repetition_penalty": args.repetition_penalty,
        "subtalker_top_k": args.subtalker_top_k,
        "subtalker_top_p": args.subtalker_top_p,
        "subtalker_temperature": args.subtalker_temperature,
    }
    return {k: v for k, v in mapping.items() if v is not None}


def _normalize_audio(wav, eps=1e-12, clip=True):
    x = np.asarray(wav)

    if np.issubdtype(x.dtype, np.integer):
        info = np.iinfo(x.dtype)

        if info.min < 0:
            y = x.astype(np.float32) / max(abs(info.min), info.max)
        else:
            mid = (info.max + 1) / 2.0
            y = (x.astype(np.float32) - mid) / mid

    elif np.issubdtype(x.dtype, np.floating):
        y = x.astype(np.float32)
        m = np.max(np.abs(y)) if y.size else 0.0

        if m <= 1.0 + 1e-6:
            pass
        else:
            y = y / (m + eps)
    else:
        raise TypeError(f"Unsupported dtype: {x.dtype}")

    if clip:
        y = np.clip(y, -1.0, 1.0)
    
    if y.ndim > 1:
        y = np.mean(y, axis=-1).astype(np.float32)

    return y


def _audio_to_tuple(audio: Any) -> Optional[Tuple[np.ndarray, int]]:
    if audio is None:
        return None

    if isinstance(audio, tuple) and len(audio) == 2 and isinstance(audio[0], int):
        sr, wav = audio
        wav = _normalize_audio(wav)
        return wav, int(sr)

    if isinstance(audio, dict) and "sampling_rate" in audio and "data" in audio:
        sr = int(audio["sampling_rate"])
        wav = _normalize_audio(audio["data"])
        return wav, sr

    return None


def _wav_to_gradio_audio(wav: np.ndarray, sr: int) -> Tuple[int, np.ndarray]:
    wav = np.asarray(wav, dtype=np.float32)
    return sr, wav


def _detect_model_kind(ckpt: str, tts: Qwen3TTSModel) -> str:
    mt = getattr(tts.model, "tts_model_type", None)
    if mt in ("custom_voice", "voice_design", "base"):
        return mt
    else:
        raise ValueError(f"Unknown Qwen-TTS model type: {mt}")


def build_demo(tts1: Qwen3TTSModel, ckpt1: str, gen_kwargs_default: Dict[str, Any], tts2: Qwen3TTSModel = None, ckpt2: str = None) -> gr.Blocks:
    # Get model kinds
    model_kind1 = _detect_model_kind(ckpt1, tts1)
    model_kind2 = _detect_model_kind(ckpt2, tts2) if tts2 else None

    # Get supported languages and speakers for model 1
    supported_langs_raw = None
    if callable(getattr(tts1.model, "get_supported_languages", None)):
        supported_langs_raw = tts1.model.get_supported_languages()

    supported_spks_raw = None
    if callable(getattr(tts1.model, "get_supported_speakers", None)):
        supported_spks_raw = tts1.model.get_supported_speakers()

    # 构建语言选项，即使模型不提供也添加默认选项
    if supported_langs_raw:
        lang_choices_disp, lang_map = _build_choices_and_map([x for x in (supported_langs_raw or [])])
    else:
        # 添加默认语言选项
        default_langs = ['Auto', 'Chinese', 'English']
        lang_choices_disp, lang_map = _build_choices_and_map(default_langs)
    
    # 为说话人添加性别分类
    # 扩展的性别映射
    gender_map = {
        'serena': '女性',
        'seren': '女性',  # 添加 seren 映射
        'vivian': '女性',
        'ono_anna': '女性',
        'sohee': '女性',
        'luna': '女性',
        'emma': '女性',
        'olivia': '女性',
        'chloe': '女性',
        'mia': '女性',
        'uncle_fu': '男性',
        'ryan': '男性',
        'aiden': '男性',
        'eric': '男性',
        'dylan': '男性',
        'noah': '男性',
        'liam': '男性',
        'william': '男性',
        'james': '男性',
        'benjamin': '男性'
    }
    
    # 扩展的默认说话人选项
    default_spks = ['serena', 'seren', 'vivian', 'luna', 'emma', 'olivia', 'chloe', 'mia', 'ryan', 'aiden', 'eric', 'dylan', 'noah', 'liam', 'william', 'james', 'benjamin']
    
    # 构建带有性别前缀的显示名称和映射
    spk_choices_disp = []
    spk_map = {}
    
    # 直接使用扩展的默认说话人列表，确保选项丰富且有意义
    for spk in default_spks:
        spk_display = _title_case_display(spk)
        gender = gender_map.get(spk.lower(), '其他')
        spk_display_with_gender = f"[{gender}] {spk_display}"
        spk_choices_disp.append(spk_display_with_gender)
        spk_map[spk_display_with_gender] = spk

    def _gen_common_kwargs() -> Dict[str, Any]:
        return dict(gen_kwargs_default)

    # 现代主题配置
    theme = gr.themes.Soft(
        primary_hue="blue",
        secondary_hue="purple",
        neutral_hue="slate",
        font=[gr.themes.GoogleFont("Inter"), gr.themes.GoogleFont("Noto Sans SC"), "sans-serif"],
        spacing_size="md",
        radius_size="lg",
    )
    
    # Prepare model choices for dropdown
    model_choices = []
    model_map = {}
    
    # Add model 1
    model_name1 = f"Model 1: {model_kind1}"
    model_choices.append(model_name1)
    model_map[model_name1] = "model1"
    
    # Add model 2 if available
    if tts2:
        model_name2 = f"Model 2: {model_kind2}"
        model_choices.append(model_name2)
        model_map[model_name2] = "model2"

    # 现代CSS样式
    css = """
    /* 全局样式 */
    .gradio-container {
        max-width: 1200px !important;
        margin: 0 auto;
        padding: 20px;
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        min-height: 100vh;
    }

    /* 标题样式 */
    .gradio-container h1 {
        font-size: 2.5rem;
        font-weight: 700;
        text-align: center;
        margin-bottom: 1rem;
        background: linear-gradient(90deg, #60a5fa, #a78bfa);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        background-clip: text;
    }

    /* 卡片样式 */
    .gradio-container .block {
        background: #1e293b;
        border-radius: 16px;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3);
        padding: 30px;
        margin-bottom: 30px;
        transition: all 0.3s ease;
        border: 1px solid #334155;
    }

    .gradio-container .block:hover {
        transform: translateY(-5px);
        box-shadow: 0 15px 35px rgba(0, 0, 0, 0.4);
        border-color: #475569;
    }

    /* 表单元素样式 */
    .gradio-container .form {
        gap: 20px;
    }

    .gradio-container .form > * {
        margin-bottom: 0 !important;
    }

    /* 文本框样式 */
    .gradio-container .textbox {
        border-radius: 12px;
        border: 2px solid #334155;
        transition: all 0.3s ease;
        background: #334155 !important;
        color: #f8fafc !important;
    }

    .gradio-container .textbox:focus-within {
        border-color: #60a5fa;
        box-shadow: 0 0 0 3px rgba(96, 165, 250, 0.2);
    }

    /* 下拉框样式 */
    .gradio-container .dropdown {
        border-radius: 12px;
        border: 2px solid #334155;
        transition: border-color 0.2s ease, box-shadow 0.2s ease;
        background: #334155 !important;
        color: #f8fafc !important;
        font-size: 16px !important;
        padding: 12px 16px !important;
        min-height: 50px !important;
        z-index: 100 !important;
    }

    .gradio-container .dropdown:focus-within {
        border-color: #60a5fa;
        box-shadow: 0 0 0 3px rgba(96, 165, 250, 0.2);
    }

    /* 下拉菜单选项样式 */
    .gradio-container .dropdown-menu {
        background: #1e293b !important;
        border-radius: 12px !important;
        border: 1px solid #334155 !important;
        box-shadow: 0 10px 30px rgba(0, 0, 0, 0.3) !important;
        padding: 8px 0 !important;
        margin-top: 4px !important;
        z-index: 10000 !important;
        animation: none !important;
        transition: none !important;
    }

    /* 下拉菜单选项样式 */
    .gradio-container .dropdown-item {
        padding: 12px 20px !important;
        margin: 2px 8px !important;
        color: #f8fafc !important;
        font-size: 15px !important;
        transition: background-color 0.15s ease, color 0.15s ease;
        cursor: pointer !important;
        border-radius: 8px !important;
        z-index: 10001 !important;
    }

    /* 下拉菜单选项悬停样式 */
    .gradio-container .dropdown-item:hover {
        background: #3b82f6 !important;
        color: white !important;
    }

    /* 下拉菜单选项选中样式 */
    .gradio-container .dropdown-item.selected {
        background: #2563eb !important;
        color: white !important;
        font-weight: 600 !important;
    }

    /* 禁用下拉菜单的默认动画 */
    .gradio-container [data-testid="dropdown-menu"] {
        animation: none !important;
        transition: none !important;
    }

    /* 确保下拉菜单的容器有足够的z-index */
    .gradio-container .block {
        z-index: 1 !important;
    }

    /* 滑块样式 */
    .gradio-container .slider {
        border-radius: 12px;
        background: #334155 !important;
        color: #f8fafc !important;
    }

    /* 按钮样式 */
    .gradio-container .button {
        border-radius: 12px;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
        border: none;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.3);
        background: #334155 !important;
        color: #f8fafc !important;
    }

    .gradio-container .button:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0, 0, 0, 0.4);
        background: #475569 !important;
    }

    .gradio-container .button:active {
        transform: translateY(0);
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.3);
    }

    /* 主要按钮样式 */
    .gradio-container .button.primary {
        background: linear-gradient(90deg, #60a5fa, #a78bfa) !important;
        color: white !important;
    }

    /* 音频播放器样式 */
    .gradio-container .audio {
        border-radius: 12px;
        border: 2px solid #334155;
        padding: 15px;
        background: #334155 !important;
        color: #f8fafc !important;
    }

    /* 标签样式 */
    .gradio-container label {
        color: #f8fafc !important;
        font-weight: 600 !important;
        font-size: 14px !important;
        margin-bottom: 8px !important;
    }

    /* 输入框占位符样式 */
    .gradio-container .textbox::placeholder {
        color: #94a3b8 !important;
    }

    /* 选项卡样式增强 */
    .gradio-container .tab {
        color: #cbd5e1 !important;
        font-weight: 600 !important;
        font-size: 16px !important;
        background: #1e293b !important;
        border: 1px solid #334155 !important;
        padding: 15px 25px !important;
        margin: 0 5px !important;
        border-radius: 10px 10px 0 0 !important;
        transition: all 0.3s ease !important;
        cursor: pointer !important;
        min-width: 150px !important;
        text-align: center !important;
    }

    .gradio-container .tab:hover {
        background: #334155 !important;
        transform: translateY(-2px) !important;
        box-shadow: 0 4px 12px rgba(0, 0, 0, 0.3) !important;
    }

    .gradio-container .tab.active {
        color: white !important;
        background: #3b82f6 !important;
        border-bottom: 3px solid #60a5fa !important;
        box-shadow: 0 4px 12px rgba(59, 130, 246, 0.3) !important;
        transform: translateY(-2px) !important;
    }

    /* 选项卡容器样式 */
    .gradio-container .tabs {
        margin-bottom: 30px !important;
        padding: 0 10px !important;
    }

    /* 状态文本样式 */
    .gradio-container .textbox[readonly] {
        background: #334155 !important;
        color: #f8fafc !important;
    }

    /* 通用文本样式 */
    .gradio-container {
        color: #f8fafc !important;
    }

    /* 标题样式 */
    .gradio-container h1, .gradio-container h2, .gradio-container h3, .gradio-container h4, .gradio-container h5, .gradio-container h6 {
        color: #f8fafc !important;
        font-weight: 700 !important;
    }

    /* 段落文本样式 */
    .gradio-container p {
        color: #cbd5e1 !important;
    }

    /* 列表文本样式 */
    .gradio-container ul, .gradio-container ol {
        color: #cbd5e1 !important;
    }

    /* 链接样式 */
    .gradio-container a {
        color: #60a5fa !important;
    }

    /* 复选框样式 */
    .gradio-container .checkbox {
        color: #f8fafc !important;
    }

    /* 单选按钮样式 */
    .gradio-container .radio {
        color: #f8fafc !important;
    }

    /* 文件上传器样式 */
    .gradio-container .file {
        color: #f8fafc !important;
    }

    /* 容器元素样式 */
    .gradio-container .container, .gradio-container .block {
        color: #f8fafc !important;
    }

    /* 卡片样式增强 */
    .gradio-container .card {
        color: #f8fafc !important;
        background: #1e293b !important;
        border: 1px solid #334155 !important;
    }

    /* 表格样式 */
    .gradio-container table {
        color: #f8fafc !important;
    }

    /* 分隔线样式 */
    .gradio-container hr {
        border-color: #334155 !important;
    }

    /* 选项卡样式 */
    .gradio-container .tabs {
        margin-bottom: 30px;
    }

    .gradio-container .tab {
        border-radius: 12px 12px 0 0;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.3s ease;
    }

    .gradio-container .tab:hover {
        background: #f1f5f9;
    }

    .gradio-container .tab.active {
        background: #3b82f6;
        color: white;
    }

    /* 加载动画 */
    @keyframes spin {
        from { transform: rotate(0deg); }
        to { transform: rotate(360deg); }
    }

    .gradio-container .loading {
        display: inline-block;
        width: 20px;
        height: 20px;
        border: 3px solid rgba(59, 130, 246, 0.3);
        border-radius: 50%;
        border-top-color: #3b82f6;
        animation: spin 1s ease-in-out infinite;
    }

    /* 响应式设计 */
    @media (max-width: 768px) {
        .gradio-container {
            padding: 10px;
        }

        .gradio-container .block {
            padding: 20px;
        }

        .gradio-container h1 {
            font-size: 2rem;
        }
    }
    """

    with gr.Blocks(theme=theme, css=css) as demo:
        # 现代标题和介绍部分
        with gr.Row():
            with gr.Column(scale=1):
                gr.Markdown(
                    f"""
<div style="text-align: center; padding: 40px 20px; background: linear-gradient(135deg, #6a11cb 0%, #2575fc 100%); border-radius: 20px; color: white; margin-bottom: 30px; box-shadow: 0 10px 30px rgba(0,0,0,0.1);">
  <h1 style="font-size: 2.8rem; margin-bottom: 15px; font-weight: 700;">Qwen3 TTS 演示</h1>
  <p style="font-size: 1.2rem; margin-bottom: 10px; color: rgba(255,255,255,0.9);">**模型:** `{ckpt1}`</p>
  <p style="font-size: 1.2rem; color: rgba(255,255,255,0.9);">**模型类型:** `{model_kind1}`</p>
</div>

<div style="background: #1e293b; border-radius: 16px; padding: 25px; margin-bottom: 30px; box-shadow: 0 5px 20px rgba(0,0,0,0.3); border: 1px solid #334155;">
  <h3 style="color: #f8fafc; margin-bottom: 15px; font-weight: 600;">功能介绍</h3>
  <ul style="list-style-type: none; padding: 0; margin: 0;">
    <li style="margin-bottom: 10px; display: flex; align-items: center;">
      <span style="background: #3b82f6; color: white; width: 24px; height: 24px; border-radius: 50%; display: flex; align-items: center; justify-content: center; margin-right: 10px; font-size: 14px; font-weight: 600;">1</span>
      <span style="color: #f8fafc; font-size: 14px;">输入待合成文本</span>
    </li>
    <li style="margin-bottom: 10px; display: flex; align-items: center;">
      <span style="background: #3b82f6; color: white; width: 24px; height: 24px; border-radius: 50%; display: flex; align-items: center; justify-content: center; margin-right: 10px; font-size: 14px; font-weight: 600;">2</span>
      <span style="color: #f8fafc; font-size: 14px;">选择合适的说话人或上传参考音频</span>
    </li>
    <li style="margin-bottom: 10px; display: flex; align-items: center;">
      <span style="background: #3b82f6; color: white; width: 24px; height: 24px; border-radius: 50%; display: flex; align-items: center; justify-content: center; margin-right: 10px; font-size: 14px; font-weight: 600;">3</span>
      <span style="color: #f8fafc; font-size: 14px;">调整语速和其他参数</span>
    </li>
    <li style="display: flex; align-items: center;">
      <span style="background: #3b82f6; color: white; width: 24px; height: 24px; border-radius: 50%; display: flex; align-items: center; justify-content: center; margin-right: 10px; font-size: 14px; font-weight: 600;">4</span>
      <span style="color: #f8fafc; font-size: 14px;">点击生成按钮，等待合成完成</span>
    </li>
  </ul>
</div>
"""
                )
        
        # Model selection using button group instead of dropdown
        model_select = None
        if tts2:
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("**选择模型**")
                    with gr.Row():
                        model_select = gr.Radio(
                            choices=model_choices,
                            value=model_choices[0],
                            interactive=True,
                            label="选择模型",
                        )

        # 统一的选项卡界面，包含所有三个功能部分
        with gr.Tabs():
            # 音色设计 选项卡
            with gr.Tab("音色设计"):
                with gr.Row():
                    with gr.Column(scale=2):
                        text_in_vd = gr.Textbox(
                            label="待合成文本",
                            lines=4,
                            placeholder="请输入要合成的文本",
                        )
                        lang_in_vd = gr.Radio(
                            choices=lang_choices_disp,
                            value="Auto",
                            interactive=True,
                            label="语言",
                        )
                        voice_desc = gr.Textbox(
                            label="音色描述",
                            lines=3,
                            placeholder="例如：一个年轻女性的声音，语速中等，音调较高",
                        )
                        speed_in_vd = gr.Slider(
                            label="语速",
                            minimum=0.5,
                            maximum=2.0,
                            step=0.1,
                            value=1.0,
                        )
                        btn_vd = gr.Button("使用自定义音色生成", variant="primary")
                    with gr.Column(scale=3):
                        audio_out_vd = gr.Audio(label="合成结果", type="numpy")
                        err_vd = gr.Textbox(label="状态", lines=2)

                def run_voice_design(text: str, lang_disp: str, design: str, speed: float, model_selection: str = None):
                    try:
                        if not text or not text.strip():
                            return None, "必须填写文本"
                        if not design or not design.strip():
                            return None, "必须填写音色描述"
                        language = lang_map.get(lang_disp, "Auto")
                        kwargs = _gen_common_kwargs()
                        kwargs["speed"] = speed
                        
                        # 选择合适的 TTS 模型
                        selected_tts = tts1
                        if model_selection:
                            model_key = model_map.get(model_selection, "model1")
                            if model_key == "model2" and tts2:
                                selected_tts = tts2
                        
                        # 尝试使用 generate_voice_design 方法
                        try:
                            wavs, sr = selected_tts.generate_voice_design(
                                text=text.strip(),
                                language=language,
                                instruct=design.strip(),
                                **kwargs,
                            )
                            return _wav_to_gradio_audio(wavs[0], sr), "生成完成"
                        except AttributeError:
                            return None, "当前模型不支持音色设计功能"
                    except Exception as e:
                        return None, f"错误: {type(e).__name__}: {e}"

                # Prepare inputs for the click event
                inputs_vd = [text_in_vd, lang_in_vd, voice_desc, speed_in_vd]
                if model_select:
                    inputs_vd.append(model_select)
                
                btn_vd.click(run_voice_design, inputs=inputs_vd, outputs=[audio_out_vd, err_vd])

            # 声音克隆 (Base) 选项卡
            with gr.Tab("声音克隆 (Base)"):
                with gr.Row():
                    with gr.Column(scale=2):
                        ref_audio = gr.Audio(
                            label="参考音频",
                            sources=["microphone", "upload"],
                            type="numpy",
                        )
                        ref_text = gr.Textbox(
                            label="参考文本",
                            lines=2,
                            placeholder="请输入参考音频中的文本",
                        )
                        xvec_only = gr.Checkbox(
                            label="仅使用说话人向量",
                            value=False,
                        )

                        text_in_vc = gr.Textbox(
                            label="目标文本",
                            lines=4,
                            placeholder="请输入要合成的文本",
                        )
                        lang_in_vc = gr.Radio(
                            choices=lang_choices_disp,
                            value="Auto",
                            interactive=True,
                            label="语言",
                        )
                        speed_in_vc = gr.Slider(
                            label="语速",
                            minimum=0.5,
                            maximum=2.0,
                            step=0.1,
                            value=1.0,
                        )
                        btn_vc = gr.Button("克隆并生成", variant="primary")

                    with gr.Column(scale=3):
                        audio_out_vc = gr.Audio(label="合成结果", type="numpy")
                        err_vc = gr.Textbox(label="状态", lines=2)

                def run_voice_clone(ref_aud, ref_txt: str, use_xvec: bool, text: str, lang_disp: str, speed: float, model_selection: str = None):
                    try:
                        if not text or not text.strip():
                            return None, "必须填写待合成文本"
                        at = _audio_to_tuple(ref_aud)
                        if at is None:
                            return None, "必须上传参考音频"
                        if (not use_xvec) and (not ref_txt or not ref_txt.strip()):
                            return None, (
                                "未勾选'仅用说话人向量'时，必须提供参考音频文本；否则请勾选'仅用说话人向量'，但效果会变差."
                            )
                        language = lang_map.get(lang_disp, "Auto")
                        kwargs = _gen_common_kwargs()
                        kwargs["speed"] = speed
                        
                        # 选择合适的 TTS 模型
                        selected_tts = tts1
                        if model_selection:
                            model_key = model_map.get(model_selection, "model1")
                            if model_key == "model2" and tts2:
                                selected_tts = tts2
                        
                        # 尝试使用 generate_voice_clone 方法
                        try:
                            wavs, sr = selected_tts.generate_voice_clone(
                                text=text.strip(),
                                language=language,
                                ref_audio=at,
                                ref_text=(ref_txt.strip() if ref_txt else None),
                                x_vector_only_mode=bool(use_xvec),
                                **kwargs,
                            )
                            return _wav_to_gradio_audio(wavs[0], sr), "生成完成"
                        except AttributeError:
                            return None, "当前模型不支持声音克隆功能"
                    except Exception as e:
                        return None, f"错误: {type(e).__name__}: {e}"

                # Prepare inputs for the click event
                inputs_vc = [ref_audio, ref_text, xvec_only, text_in_vc, lang_in_vc, speed_in_vc]
                if model_select:
                    inputs_vc.append(model_select)
                
                btn_vc.click(
                    run_voice_clone,
                    inputs=inputs_vc,
                    outputs=[audio_out_vc, err_vc],
                )

            # TTS (CustomVoice) 选项卡
            with gr.Tab("语音合成 (CustomVoice)"):
                with gr.Row():
                    with gr.Column(scale=2):
                        text_in_cv = gr.Textbox(
                            label="待合成文本",
                            lines=4,
                            placeholder="请输入要合成的文本",
                        )
                        lang_in_cv = gr.Radio(
                            choices=lang_choices_disp,
                            value="Auto",
                            interactive=True,
                            label="语言",
                        )
                        
                        spk_in_cv = gr.Radio(
                            choices=spk_choices_disp,
                            value=spk_choices_disp[0] if spk_choices_disp else None,
                            interactive=True,
                            label="说话人",
                        )
                        
                        # 添加风格选项
                        style_options = [
                            "正常",
                            "欢快",
                            "悲伤",
                            "愤怒",
                            "惊讶",
                            "温柔",
                            "严肃",
                            "活泼"
                        ]
                        style_select = gr.Radio(
                            choices=style_options,
                            value="正常",
                            interactive=True,
                            label="风格",
                        )
                        
                        style_instruct = gr.Textbox(
                            label="自定义风格指令（可选）",
                            lines=2,
                            placeholder="例如：用特别伤心的语气说，语速较慢",
                        )
                        speed_in_cv = gr.Slider(
                            label="语速",
                            minimum=0.5,
                            maximum=2.0,
                            step=0.1,
                            value=1.0,
                        )
                        btn_cv = gr.Button("生成语音", variant="primary")
                    with gr.Column(scale=3):
                        audio_out_cv = gr.Audio(label="合成结果", type="numpy")
                        err_cv = gr.Textbox(label="状态", lines=2)

                def run_custom_voice(text: str, lang_disp: str, spk_disp: str, style: str, instruct: str, speed: float, model_selection: str = None):
                    try:
                        if not text or not text.strip():
                            return None, "必须填写文本"
                        if not spk_disp:
                            return None, "必须选择说话人"
                        language = lang_map.get(lang_disp, "Auto")
                        speaker = spk_map.get(spk_disp, spk_disp)
                        kwargs = _gen_common_kwargs()
                        kwargs["speed"] = speed
                        
                        # 风格映射字典
                        style_map = {
                            "正常": "用正常的语气说",
                            "欢快": "用欢快、活泼的语气说，语速稍快",
                            "悲伤": "用悲伤、低沉的语气说，语速稍慢",
                            "愤怒": "用愤怒、激烈的语气说",
                            "惊讶": "用惊讶、意外的语气说",
                            "温柔": "用温柔、柔和的语气说",
                            "严肃": "用严肃、正式的语气说",
                            "活泼": "用活泼、生动的语气说"
                        }
                        
                        # 生成最终的风格指令
                        final_instruct = style_map.get(style, "用正常的语气说")
                        if instruct and instruct.strip():
                            final_instruct = instruct.strip()
                        
                        # 选择合适的 TTS 模型
                        selected_tts = tts1
                        if model_selection:
                            model_key = model_map.get(model_selection, "model1")
                            if model_key == "model2" and tts2:
                                selected_tts = tts2
                        
                        # 尝试使用 generate_custom_voice 方法
                        try:
                            wavs, sr = selected_tts.generate_custom_voice(
                                text=text.strip(),
                                language=language,
                                speaker=speaker,
                                instruct=final_instruct if final_instruct != "用正常的语气说" else None,
                                **kwargs,
                            )
                            return _wav_to_gradio_audio(wavs[0], sr), "生成完成"
                        except AttributeError:
                            return None, "当前模型不支持 CustomVoice 功能"
                    except Exception as e:
                        return None, f"错误: {type(e).__name__}: {e}"

                # Prepare inputs for the click event
                inputs_cv = [text_in_cv, lang_in_cv, spk_in_cv, style_select, style_instruct, speed_in_cv]
                if model_select:
                    inputs_cv.append(model_select)
                
                btn_cv.click(run_custom_voice, inputs=inputs_cv, outputs=[audio_out_cv, err_cv])

        gr.Markdown(
            """
**Disclaimer (免责声明)**  
- The audio is automatically generated/synthesized by an AI model solely to demonstrate the model's capabilities; it may be inaccurate or inappropriate, does not represent the views of the developer/operator, and does not constitute professional advice. You are solely responsible for evaluating, using, distributing, or relying on this audio; to the maximum extent permitted by applicable law, the developer/operator disclaims liability for any direct, indirect, incidental, or consequential damages arising from the use of or inability to use the audio, except where liability cannot be excluded by law. Do not use this service to intentionally generate or replicate unlawful, harmful, defamatory, fraudulent, deepfake, or privacy/publicity/copyright/trademark‑infringing content; if a user prompts, supplies materials, or otherwise facilitates any illegal or infringing conduct, the user bears all legal consequences and the developer/operator is not responsible.
- 音频由人工智能模型自动生成/合成，仅用于体验与展示模型效果，可能存在不准确或不当之处；其内容不代表开发者/运营方立场，亦不构成任何专业建议。用户应自行评估并承担使用、传播或依赖该音频所产生的一切风险与责任；在适用法律允许的最大范围内，开发者/运营方不对因使用或无法使用本音频造成的任何直接、间接、附带或后果性损失承担责任（法律另有强制规定的除外）。严禁利用本服务故意引导生成或复制违法、有害、诽谤、欺诈、深度伪造、侵犯隐私/肖像/著作权/商标等内容；如用户通过提示词、素材或其他方式实施或促成任何违法或侵权行为，相关法律后果由用户自行承担，与开发者/运营方无关。
"""
        )

    return demo


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if not args.checkpoint and not args.checkpoint_pos:
        parser.print_help()
        return 0

    # Load model 1
    ckpt1 = _resolve_checkpoint(args)
    dtype = _dtype_from_str(args.dtype)
    attn_impl = "flash_attention_2" if args.flash_attn else None

    tts1 = Qwen3TTSModel.from_pretrained(
        ckpt1,
        device_map=args.device,
        dtype=dtype,
        attn_implementation=attn_impl,
    )

    # Load model 2 if provided
    tts2 = None
    ckpt2 = args.checkpoint2
    if ckpt2:
        tts2 = Qwen3TTSModel.from_pretrained(
            ckpt2,
            device_map=args.device,
            dtype=dtype,
            attn_implementation=attn_impl,
        )

    gen_kwargs_default = _collect_gen_kwargs(args)
    demo = build_demo(tts1, ckpt1, gen_kwargs_default, tts2, ckpt2)

    launch_kwargs: Dict[str, Any] = dict(
        server_name=args.ip,
        server_port=args.port,
        share=args.share,
        ssl_verify=True if args.ssl_verify else False,
    )
    if args.ssl_certfile is not None:
        launch_kwargs["ssl_certfile"] = args.ssl_certfile
    if args.ssl_keyfile is not None:
        launch_kwargs["ssl_keyfile"] = args.ssl_keyfile

    # 禁用队列系统以解决请求被中止的问题
    demo.launch(**launch_kwargs)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
