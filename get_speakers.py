from qwen_tts import Qwen3TTSModel

# 加载模型
model = Qwen3TTSModel.from_pretrained(
    "Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice",
    device_map="cpu",
    dtype="float32",
    attn_implementation=None,
)

# 获取支持的说话人
speakers = model.model.get_supported_speakers()
print("支持的说话人:")
for speaker in speakers:
    print(f"- {speaker}")

# 关闭模型
model = None