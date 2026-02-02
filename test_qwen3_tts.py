# 简单测试 Qwen3-TTS 是否能够正常工作
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

try:
    print("正在加载 Qwen3-TTS 模型...")
    # 使用较小的模型版本
    model = Qwen3TTSModel.from_pretrained(
        "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
        device_map="cpu",  # 使用 CPU 避免 GPU 相关问题
        dtype=torch.float32,
        attn_implementation=None,  # 禁用 FlashAttention
    )
    
    print("模型加载成功！")
    print("正在测试语音合成...")
    
    # 测试语音合成
    wavs, sr = model.generate_custom_voice(
        text="你好，这是 Qwen3-TTS 的测试语音。",
        language="Chinese",
        speaker="Vivian",
    )
    
    print(f"语音合成成功！生成的音频长度: {len(wavs[0])} 采样点，采样率: {sr} Hz")
    
    # 保存生成的音频
    sf.write("test_output.wav", wavs[0], sr)
    print("音频已保存到 test_output.wav")
    
    print("\nQwen3-TTS 部署成功！")
except Exception as e:
    print(f"错误: {type(e).__name__}: {e}")
    import traceback
    traceback.print_exc()
