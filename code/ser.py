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

# 为每个情绪定义对应的治愈文案
healing_texts = {
    'hap': "你现在的好心情是珍贵的，继续保持内心的阳光，拥抱每一个美好的时刻。",
    'sad': "难过的时候请允许自己慢下来，给自己多一点耐心与温柔，明天会越来越好。",
    'ang': "愤怒是你的保护信号，深呼吸一下，给自己一点时间，让心情慢慢平复。",
    'neu': "平静也是一种力量，保持当下的觉察，你已经在稳稳地前进。"
}

label_display = {
    'hap': 'happy',
    'sad': 'sad',
    'ang': 'angry',
    'neu': 'neutral'
}

# 读取音频并预处理
sample_rate = 16000
audio_path = "../audio/unknown.wav"  # 修改此路径为你的音频文件
waveform, sr = torchaudio.load(audio_path)
print(f"音频形状: {waveform.shape}, 采样率: {sr}")

# 如果是多声道，转换为单声道
if waveform.shape[0] > 1:
    waveform = waveform.mean(dim=0, keepdim=True)

# 重新采样到模型期望的 16k
if sr != sample_rate:
    resampler = torchaudio.transforms.Resample(sr, sample_rate)
    waveform = resampler(waveform)
    print(f"已重新采样到 {sample_rate} Hz")

# 推理并输出情绪与治愈文案
with torch.no_grad():
    logits = model(waveform)
    pred_idx = logits.argmax().item()
    pred_label = labels[pred_idx]
    display_label = label_display.get(pred_label, pred_label)
    healing = healing_texts.get(pred_label, "你所感受到的情绪都值得被理解和接纳，给自己多一点温柔。")

print("================ 情绪识别结果 =================")
print(f"预测情绪: {display_label}")
print(f"对应治愈文案: {healing}")
print(f"Logits: {logits}")
