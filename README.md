# 语音情绪识别项目
## 项目简介
基于 SpeechBrain 预训练模型的语音情绪识别工具，可识别音频中的情绪类别（happy/sad/angry/neutral），并为识别结果生成对应的治愈文案。

## 新增功能
- 识别情绪后自动输出对应治愈文案
- 支持语音与文本两种输入方式
- 文本情绪识别采用更强的 Transformer 情感分类模型（英文输入使用 Hugging Face DistilBERT 模型）
- 支持多声道音频自动合并为单声道
- 支持非 16kHz 音频自动重采样到模型所需采样率

## 环境依赖
- Python 3.9
- SpeechBrain
- PyTorch
- Transformers
- Torchaudio

## 使用方法
1. 安装依赖：
   ```bash
   pip install speechbrain torch transformers torchaudio
   ```
2. 准备音频文件，推荐格式：16kHz 单声道 WAV，或者直接输入要识别的文本。
3. 运行代码：
   - 识别音频：
     ```bash
     python code/ser.py --audio ./audio/unknown.wav
     ```
   - 识别文本：
     ```bash
     python code/ser.py --text "我今天很开心"
     ```
   - 自动识别输入类型：
     ```bash
     python code/ser.py --input "我今天很难过"
     ```
4. 程序运行后会输出：
   - 预测情绪
   - 对应治愈文案
   - logits 分数（音频输入时）

## 配置说明
- `code/ser.py` 当前使用本地加载的 `wav2vec2` 基础模型和预训练情绪分类头。
- 文本情绪识别使用 Hugging Face 模型 `bhadresh-savani/distilbert-base-uncased-emotion`，中文输入会回退到关键词规则。
- 识别标签映射为：
  - `hap` → happy
  - `sad` → sad
  - `ang` → angry
  - `neu` → neutral

## 注意事项
- 模型首次运行会自动下载，需保证网络通畅。
- 带伴奏/噪音的音频会影响识别准确率，建议使用纯人声干声。
- 如果你希望扩展治愈文案，可直接编辑 `code/ser.py` 中的 `healing_texts` 字典。