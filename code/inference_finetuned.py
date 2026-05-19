#!/usr/bin/env python3
"""
使用微调模型进行情感识别的推理脚本
"""

import os
import sys
import argparse
import torch
import torchaudio
from pathlib import Path

SAMPLE_RATE = 16000
NUM_CLASSES = 4

LABEL_TO_IDX = {
    'hap': 0,
    'sad': 1,
    'ang': 2,
    'neu': 3,
}

IDX_TO_LABEL = {v: k for k, v in LABEL_TO_IDX.items()}

LABEL_DISPLAY = {
    'hap': 'happy',
    'sad': 'sad',
    'ang': 'angry',
    'neu': 'neutral',
}

HEALING_TEXTS = {
    'hap': "你现在的好心情是珍贵的，继续保持内心的阳光，拥抱每一个美好的时刻。",
    'sad': "难过的时候请允许自己慢下来，给自己多一点耐心与温柔，明天会越来越好。",
    'ang': "愤怒是你的保护信号，深呼吸一下，给自己一点时间，让心情慢慢平复。",
    'neu': "平静也是一种力量，保持当下的觉察，你已经在稳稳地前进。"
}


class FinetuedEmotionClassifier(torch.nn.Module):
    """微调后的情感分类模型"""
    
    def __init__(self, wav2vec2_path: str, num_classes: int = 4):
        super().__init__()
        from transformers import Wav2Vec2Model
        
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(wav2vec2_path, local_files_only=True)
        for param in self.wav2vec2.parameters():
            param.requires_grad = False
        
        self.dropout = torch.nn.Dropout(0.3)
        self.classifier = torch.nn.Linear(768, num_classes)
    
    def forward(self, waveform):
        with torch.no_grad():
            outputs = self.wav2vec2(waveform)
        hidden_states = outputs.last_hidden_state
        pooled = hidden_states.mean(dim=1)
        logits = self.classifier(self.dropout(pooled))
        return logits


def load_finetuned_model(wav2vec2_path: str, model_weight_path: str, device: str = 'cpu'):
    """加载微调后的模型"""
    model = FinetuedEmotionClassifier(wav2vec2_path, num_classes=NUM_CLASSES)
    state_dict = torch.load(model_weight_path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def predict_audio_finetuned(audio_path: str, model, device: str = 'cpu'):
    """使用微调模型预测音频情感"""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")
    
    waveform, sr = torchaudio.load(audio_path)
    print(f"音频形状: {waveform.shape}, 采样率: {sr}")
    
    # 多声道转单声道
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    # 重采样
    if sr != SAMPLE_RATE:
        resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
        waveform = resampler(waveform)
        print(f"已重新采样到 {SAMPLE_RATE} Hz")
    
    # VAD 降噪（可选）
    try:
        from torchaudio.transforms import Vad
        vad = Vad(sample_rate=SAMPLE_RATE)
        waveform = vad(waveform)
        print("已进行 VAD 降噪处理")
    except:
        pass
    
    waveform = waveform.to(device)
    
    with torch.no_grad():
        logits = model(waveform)
        pred_idx = logits.argmax(dim=1).item()
        pred_label = IDX_TO_LABEL[pred_idx]
        confidence = torch.softmax(logits, dim=1)[0, pred_idx].item()
    
    return pred_label, confidence, logits


def output_result(pred_label: str, source: str, confidence: float = None, logits=None):
    """输出识别结果"""
    display_label = LABEL_DISPLAY.get(pred_label, pred_label)
    healing = HEALING_TEXTS.get(pred_label, "你所感受到的情绪都值得被理解和接纳，给自己多一点温柔。")
    
    print("================ 情绪识别结果（微调模型）=================")
    print(f"输入来源: {source}")
    print(f"预测情绪: {display_label}")
    if confidence is not None:
        print(f"置信度: {confidence:.4f}")
    print(f"对应治愈文案: {healing}")
    if logits is not None:
        print(f"Logits: {logits}")


def main():
    parser = argparse.ArgumentParser(description="使用微调模型进行情感识别")
    parser.add_argument("--audio", type=str, help="音频文件路径")
    parser.add_argument("--model-weights", required=True, help="微调模型权重文件路径")
    parser.add_argument("--wav2vec2-path", required=True, help="Wav2Vec2 模型路径")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="设备")
    
    args = parser.parse_args()
    
    print(f"使用设备: {args.device}")
    print(f"加载模型权重: {args.model_weights}")
    
    # 加载模型
    model = load_finetuned_model(args.wav2vec2_path, args.model_weights, device=args.device)
    
    if args.audio:
        pred_label, confidence, logits = predict_audio_finetuned(args.audio, model, device=args.device)
        output_result(pred_label, f"音频: {args.audio}", confidence=confidence, logits=logits)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
