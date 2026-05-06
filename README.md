# 语音情绪识别项目
## 项目简介
基于 SpeechBrain 预训练模型的语音情绪识别工具，可识别音频中的情绪类别（happy/sad/angry/neutral）。

## 环境依赖
- Python 3.9
- SpeechBrain
- PyTorch
- Transformers

## 使用方法
1.  安装依赖：`pip install speechbrain torch transformers`
2.  音频格式：16kHz 单声道 WAV
3.  运行代码：`python code/ser.py`

## 注意事项
- 模型首次运行会自动下载，需保证网络通畅
- 带伴奏/噪音的音频会影响识别准确率，建议使用纯人声干声
