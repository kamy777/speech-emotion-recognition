import torch
import torchaudio
import argparse
import os

# 本地模型路径
script_dir = os.path.dirname(os.path.abspath(__file__))
wav2vec2_path = os.path.join(script_dir, "wav2vec2_checkpoints/models--facebook--wav2vec2-base/snapshots/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8")
emotion_model_path = os.path.expanduser("~/.cache/huggingface/hub/models--speechbrain--emotion-recognition-wav2vec2-IEMOCAP/snapshots/117a9c3dff08be81a3628eecf6a66b547ec1659b")

model = None

# 创建新的分类模型 - 使用 Wav2Vec2Model + 自定义分类头
class EmotionClassifier(torch.nn.Module):
    def __init__(self, wav2vec2, output_mlp_weight, num_classes=4):
        super().__init__()
        self.wav2vec2 = wav2vec2
        for param in self.wav2vec2.parameters():
            param.requires_grad = False
        self.classifier = torch.nn.Linear(768, num_classes)
        if output_mlp_weight.shape == (num_classes, 768):
            self.classifier.weight.data = output_mlp_weight
            self.classifier.bias.data = torch.zeros(num_classes)

    def forward(self, x):
        with torch.no_grad():
            outputs = self.wav2vec2(x)
            hidden_states = outputs.last_hidden_state
            pooled = hidden_states.mean(dim=1)
            logits = self.classifier(pooled)
            return logits


def load_audio_model():
    global model
    if model is not None:
        return model
    from transformers import Wav2Vec2Model
    wav2vec2 = Wav2Vec2Model.from_pretrained(wav2vec2_path, local_files_only=True)
    emotion_state_dict = torch.load(f"{emotion_model_path}/model.ckpt", map_location="cpu")
    output_mlp_weight = emotion_state_dict['0.w.weight']
    print(f"情感分类头权重形状: {output_mlp_weight.shape}")
    model = EmotionClassifier(wav2vec2, output_mlp_weight)
    model.eval()
    return model

text_pipeline = None
TEXT_MODEL_NAME = "bhadresh-savani/distilbert-base-uncased-emotion"


def load_text_model():
    global text_pipeline
    if text_pipeline is not None:
        return text_pipeline
    from transformers import pipeline
    text_pipeline = pipeline("text-classification", model=TEXT_MODEL_NAME, return_all_scores=True)
    return text_pipeline


def contains_chinese(text: str) -> bool:
    return any("\u4e00" <= ch <= "\u9fff" for ch in text)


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

labels = [label_map[i] for i in range(4)]
print("模型标签:", labels)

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

sample_rate = 16000


def classify_text(text: str) -> str:
    if not text.strip():
        return 'neu'

    if contains_chinese(text):
        return classify_text_with_keywords(text)

    try:
        classifier = load_text_model()
        results = classifier(text[:512])[0]
        if isinstance(results, dict):
            # 单标签输出
            label = results['label'].lower()
        else:
            # 使用最高分标签
            label = max(results, key=lambda item: item['score'])['label'].lower()

        if 'sad' in label or label == 'sadness' or 'fear' in label:
            return 'sad'
        if 'anger' in label or label == 'disgust':
            return 'ang'
        if 'joy' in label or 'love' in label:
            return 'hap'
        return 'neu'
    except Exception as e:
        print(f"文本情绪模型加载失败，回退到关键词规则: {e}")
        return classify_text_with_keywords(text)


def classify_text_with_keywords(text: str) -> str:
    text_lower = text.lower()
    if any(word in text_lower for word in ['angry', 'anger', '愤怒', '生气', '气愤', '恼火', '暴怒', '恼']):
        return 'ang'
    if any(word in text_lower for word in ['sad', 'sadness', '伤心', '难过', '悲伤', '沮丧', '失落', '无助']):
        return 'sad'
    if any(word in text_lower for word in ['happy', 'joy', '开心', '快乐', '高兴', '喜悦', '幸福', '满足']):
        return 'hap'
    if any(word in text_lower for word in ['neutral', '平静', '冷静', '正常', '无感', '淡定', '还好', '一般']):
        return 'neu'
    if any(word in text_lower for word in ['love', '喜欢', '感激', '感谢', '温暖']):
        return 'hap'
    if any(word in text_lower for word in ['hate', '讨厌', '厌恶', '憎恨']):
        return 'ang'
    return 'neu'


def output_result(pred_label: str, source: str, logits=None):
    display_label = label_display.get(pred_label, pred_label)
    healing = healing_texts.get(pred_label, "你所感受到的情绪都值得被理解和接纳，给自己多一点温柔。")
    print("================ 情绪识别结果 =================")
    print(f"输入来源: {source}")
    print(f"预测情绪: {display_label}")
    print(f"对应治愈文案: {healing}")
    if logits is not None:
        print(f"Logits: {logits}")


def predict_audio(audio_path: str):
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")
    waveform, sr = torchaudio.load(audio_path)
    print(f"音频形状: {waveform.shape}, 采样率: {sr}")
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(sr, sample_rate)
        waveform = resampler(waveform)
        print(f"已重新采样到 {sample_rate} Hz")
    model = load_audio_model()
    with torch.no_grad():
        logits = model(waveform)
        pred_idx = logits.argmax().item()
        pred_label = labels[pred_idx]
    output_result(pred_label, f"音频: {audio_path}", logits=logits)


def predict_text(text: str):
    pred_label = classify_text(text)
    output_result(pred_label, "文本输入")


def main():
    parser = argparse.ArgumentParser(description="语音/文本情绪识别工具")
    parser.add_argument("--audio", type=str, help="音频文件路径，例如 ./audio/unknown.wav")
    parser.add_argument("--text", type=str, help="文本内容，例如 '我很高兴' ")
    parser.add_argument("--input", type=str, help="自动识别输入: 若是音频文件则识别音频，否则按文本识别")
    args = parser.parse_args()

    if args.input:
        if os.path.exists(args.input) and args.input.lower().endswith(('.wav', '.flac', '.mp3', '.m4a', '.ogg')):
            predict_audio(args.input)
            return
        predict_text(args.input)
        return

    if args.audio:
        predict_audio(args.audio)

    if args.text:
        predict_text(args.text)

    if not args.audio and not args.text and not args.input:
        default_audio = os.path.join(os.path.dirname(__file__), "..", "audio", "unknown.wav")
        if os.path.exists(default_audio):
            print("未指定输入，使用默认音频文件进行识别：", default_audio)
            predict_audio(default_audio)
        else:
            parser.print_help()


if __name__ == "__main__":
    main()
