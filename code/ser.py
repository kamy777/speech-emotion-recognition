# 使用 transformers 直接加载本地 wav2vec2 模型
from transformers import Wav2Vec2Model, Wav2Vec2FeatureExtractor
import torch
import torchaudio
import os

# 本地模型路径
wav2vec2_path = "wav2vec2_checkpoints/models--facebook--wav2vec2-base/snapshots/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8"
emotion_model_path = os.path.expanduser("~/.cache/huggingface/hub/models--speechbrain--emotion-recognition-wav2vec2-IEMOCAP/snapshots/117a9c3dff08be81a3628eecf6a66b547ec1659b")

# 加载 wav2vec2 基础模型 (不是 ForSequenceClassification)
wav2vec2 = Wav2Vec2Model.from_pretrained(wav2vec2_path)
feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(wav2vec2_path)

# 加载情感分类头
emotion_state_dict = torch.load(f"{emotion_model_path}/model.ckpt", map_location="cpu")
# 提取分类层的权重 - 正确的键名是 '0.w.weight'
output_mlp_weight = emotion_state_dict['0.w.weight']
print(f"情感分类头权重形状: {output_mlp_weight.shape}")

# 创建新的分类模型 - 使用 Wav2Vec2Model + 自定义分类头
class EmotionClassifier(torch.nn.Module):
    def __init__(self, wav2vec2, num_classes=4):
        super().__init__()
        self.wav2vec2 = wav2vec2
        # 冻结 wav2vec2 参数
        for param in self.wav2vec2.parameters():
            param.requires_grad = False
        # 自定义分类头
        self.classifier = torch.nn.Linear(768, num_classes)
        # 加载预训练的分类头权重
        if output_mlp_weight.shape == (num_classes, 768):
            self.classifier.weight.data = output_mlp_weight
            self.classifier.bias.data = torch.zeros(num_classes)
    
    def forward(self, x):
        with torch.no_grad():
            # 获取 wav2vec2 的输出
            outputs = self.wav2vec2(x)
            # 使用最后的隐藏状态
            hidden_states = outputs.last_hidden_state
            # 平均池化
            pooled = hidden_states.mean(dim=1)
            # 分类
            logits = self.classifier(pooled)
            return logits

model = EmotionClassifier(wav2vec2)
model.eval()

# 加载标签 - 解析 label_encoder.txt
label_map = {}
with open(f"{emotion_model_path}/label_encoder.txt", "r") as f:
    for line in f.readlines():
        line = line.strip()
        if '=>' in line and not line.startswith('=') and 'starting_index' not in line:
            parts = line.split('=>')
            label = parts[0].strip().strip("'")
            idx = int(parts[1].strip())
            label_map[idx] = label

# 按索引排序标签，包含所有4个情绪
labels = [label_map[i] for i in range(4)]
print("模型标签:", labels)

# 测试代码：生成正弦波音频
sample_rate = 16000
duration = 3
frequency = 440
t = torch.linspace(0, duration, int(sample_rate * duration))
waveform = torch.sin(2 * torch.pi * frequency * t).unsqueeze(0)

# 保存测试音频
torchaudio.save("test_audio.wav", waveform, sample_rate)

# 加载音频
audio_path = "../audio/unknown.wav"  # 修改此路径为你的音频文件
waveform, sr = torchaudio.load(audio_path)
print(f"音频形状: {waveform.shape}, 采样率: {sr}")

# 推理
with torch.no_grad():
    logits = model(waveform)
    pred_idx = logits.argmax().item()
    print(f"预测结果: {labels[pred_idx]}")
    print(f"Logits: {logits}")
