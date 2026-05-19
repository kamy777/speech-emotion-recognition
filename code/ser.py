import torch
import torchaudio
import argparse
import os

# 本地模型路径
script_dir = os.path.dirname(os.path.abspath(__file__))
wav2vec2_path = os.path.join(script_dir, "wav2vec2_checkpoints/models--facebook--wav2vec2-base/snapshots/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8")
emotion_model_path = os.path.expanduser("~/.cache/huggingface/hub/models--speechbrain--emotion-recognition-wav2vec2-IEMOCAP/snapshots/117a9c3dff08be81a3628eecf6a66b547ec1659b")
# 微调模型路径（CASIA 中文数据集微调，验证精度 85%）
finetuned_model_path = os.path.join(os.path.dirname(script_dir), "finetuned_model_advanced", "best_model.pt")

model = None
using_finetuned = False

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


class FinetunedEmotionClassifier(torch.nn.Module):
    """微调后的情感分类模型 — CASIA 中文数据集 85% 验证精度"""
    def __init__(self, wav2vec2, num_classes=4):
        super().__init__()
        self.wav2vec2 = wav2vec2
        for param in self.wav2vec2.parameters():
            param.requires_grad = False
        self.dropout = torch.nn.Dropout(0.3)
        self.classifier = torch.nn.Linear(768, num_classes)

    def forward(self, x):
        with torch.no_grad():
            outputs = self.wav2vec2(x)
            hidden_states = outputs.last_hidden_state
            pooled = hidden_states.mean(dim=1)
            logits = self.classifier(self.dropout(pooled))
            return logits


def load_audio_model():
    global model, using_finetuned
    if model is not None:
        return model
    from transformers import Wav2Vec2Model

    # 优先尝试加载 CASIA 微调模型
    if os.path.exists(finetuned_model_path):
        try:
            print(f"加载微调模型: {finetuned_model_path}")
            wav2vec2 = Wav2Vec2Model.from_pretrained(wav2vec2_path, local_files_only=True)
            model = FinetunedEmotionClassifier(wav2vec2)
            state_dict = torch.load(finetuned_model_path, map_location="cpu")
            model.load_state_dict(state_dict)
            model.eval()
            using_finetuned = True
            print("✓ 已加载 CASIA 微调模型 (验证精度 85%)")
            return model
        except Exception as e:
            print(f"微调模型加载失败: {e}，回退到原始模型")

    # 回退到原始 SpeechBrain 模型
    print("加载原始 SpeechBrain 模型...")
    wav2vec2 = Wav2Vec2Model.from_pretrained(wav2vec2_path, local_files_only=True)
    emotion_state_dict = torch.load(f"{emotion_model_path}/model.ckpt", map_location="cpu")
    output_mlp_weight = emotion_state_dict['0.w.weight']
    print(f"情感分类头权重形状: {output_mlp_weight.shape}")
    model = EmotionClassifier(wav2vec2, output_mlp_weight)
    model.eval()
    using_finetuned = False
    print("✓ 已加载原始 SpeechBrain 模型")
    return model

text_pipeline = None
# 优先使用中文情绪专用模型，若加载失败回退到英文模型
TEXT_MODEL_NAME = "uer/roberta-base-finetuned-chinese-emotion"
TEXT_MODEL_FALLBACK = "bhadresh-savani/distilbert-base-uncased-emotion"


def load_text_model():
    global text_pipeline
    if text_pipeline is not None:
        return text_pipeline
    from transformers import pipeline
    try:
        # 尝试加载中文专用模型
        text_pipeline = pipeline(
            "text-classification", 
            model=TEXT_MODEL_NAME, 
            return_all_scores=True,
            device=0 if torch.cuda.is_available() else -1
        )
        print(f"已加载中文情绪模型: {TEXT_MODEL_NAME}")
    except Exception as e:
        print(f"中文模型加载失败，回退到英文模型: {e}")
        text_pipeline = pipeline(
            "text-classification", 
            model=TEXT_MODEL_FALLBACK, 
            return_all_scores=True,
            device=0 if torch.cuda.is_available() else -1
        )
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

# 微调模型的标签顺序（与原始 IEMOCAP 不同）
FINETUNED_LABELS = ['hap', 'sad', 'ang', 'neu']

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
    """基于关键词的中文情绪分类（覆盖更多日常表达）"""
    text_lower = text.lower()
    
    # 愤怒/生气类
    anger_words = ['愤怒', '生气', '气愤', '恼火', '暴怒', '恼', '炸毛', '不爽', '窝火', '气急', 
                   'angry', 'anger', '讨厌', '厌恶', '憎恨', '烦', '烦死']
    # 悲伤/难过类
    sad_words = ['伤心', '难过', '悲伤', '沮丧', '失落', '无助', '委屈', '心酸', '心寒', 'emo',
                 'sad', 'sadness', '哭', '伤', '痛', '悲']
    # 开心/快乐类
    happy_words = ['开心', '快乐', '高兴', '喜悦', '幸福', '满足', '美滋滋', '甜', '爽', '雀跃',
                   'happy', 'joy', '喜欢', '感激', '感谢', '温暖', '棒', '太好了']
    # 平静/中性类
    neutral_words = ['平静', '冷静', '正常', '无感', '淡定', '还好', '一般', '普通', '无所谓',
                     'neutral', '不错', '挺好', '还可以']
    
    if any(word in text_lower for word in anger_words):
        return 'ang'
    if any(word in text_lower for word in sad_words):
        return 'sad'
    if any(word in text_lower for word in happy_words):
        return 'hap'
    if any(word in text_lower for word in neutral_words):
        return 'neu'
    return 'neu'


def output_result(pred_label: str, source: str, logits=None):
    display_label = label_display.get(pred_label, pred_label)
    healing = healing_texts.get(pred_label, "你所感受到的情绪都值得被理解和接纳，给自己多一点温柔。")
    print("================ 情绪识别结果 =================")
    if using_finetuned:
        print("模型: CASIA 中文微调模型 (精度 85%)")
    print(f"输入来源: {source}")
    print(f"预测情绪: {display_label}")
    if logits is not None:
        probs = torch.softmax(logits, dim=-1).squeeze()
        # 根据模型类型使用正确的标签顺序
        label_list = FINETUNED_LABELS if using_finetuned else labels
        print(f"置信度: {[f'{label_display.get(label_list[i], label_list[i])}: {probs[i].item():.3f}' for i in range(len(label_list))]}")
        print(f"Logits: {logits}")
    print(f"对应治愈文案: {healing}")


def predict_audio(audio_path: str):
    """音频情绪识别，包含中文语音降噪处理"""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")
    waveform, sr = torchaudio.load(audio_path)
    print(f"音频形状: {waveform.shape}, 采样率: {sr}")
    
    # 多声道转单声道
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    # 重采样到目标采样率
    if sr != sample_rate:
        resampler = torchaudio.transforms.Resample(sr, sample_rate)
        waveform = resampler(waveform)
        print(f"已重新采样到 {sample_rate} Hz")
    
    # 新增：中文语音降噪（适配中文语音常见噪声）
    try:
        from torchaudio.transforms import Vad
        vad = Vad(sample_rate=sample_rate)
        waveform = vad(waveform)  # 去除静音/噪声段
        print("已进行 VAD 降噪处理")
    except Exception as e:
        print(f"VAD 处理跳过: {e}")
    
    model = load_audio_model()
    with torch.no_grad():
        logits = model(waveform)
        pred_idx = logits.argmax().item()
        active_labels = FINETUNED_LABELS if using_finetuned else labels
        pred_label = active_labels[pred_idx]
    output_result(pred_label, f"音频: {audio_path}", logits=logits)


def map_external_label(external_label: str) -> str:
    """将外部数据集标签统一映射到你的4类体系"""
    external_label = str(external_label).lower().strip()
    label_mapping = {
        # 喜悦/快乐映射
        '喜悦': 'hap', '快乐': 'hap', '喜': 'hap', '高兴': 'hap',
        'happy': 'hap', 'joy': 'hap', 'hap': 'hap',
        # 悲伤映射
        '悲伤': 'sad', '哀': 'sad', '难过': 'sad', '恐惧': 'sad',
        '沮丧': 'sad', '失落': 'sad', 'sad': 'sad', 'sadness': 'sad',
        # 愤怒/厌恶映射
        '愤怒': 'ang', '怒': 'ang', '厌恶': 'ang', '生气': 'ang',
        'angry': 'ang', 'anger': 'ang', 'disgust': 'ang', 'ang': 'ang',
        # 平静/中性映射（包括惊讶）
        '平静': 'neu', '中性': 'neu', '惊讶': 'neu', '正常': 'neu',
        'neutral': 'neu', 'surprise': 'neu', 'neu': 'neu',
    }
    return label_mapping.get(external_label, 'neu')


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
