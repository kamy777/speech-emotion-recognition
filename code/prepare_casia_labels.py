#!/usr/bin/env python3
"""
CASIA 微调数据准备脚本 - 生成标签映射文件
"""

import json
from pathlib import Path
import argparse


def generate_label_manifest(dataset_root: str, output_file: str):
    """
    为 CASIA 数据集生成标签映射文件
    
    CASIA 数据集结构:
    dataset_root/
    ├── speaker1/
    │   ├── happy/
    │   │   ├── 201.wav
    │   │   └── ...
    │   ├── sad/
    │   ├── angry/
    │   └── ...
    ├── speaker2/
    └── ...
    """
    
    dataset_root = Path(dataset_root)
    labels_dict = {}
    
    emotion_mapping = {
        'happy': 'hap',
        'sad': 'sad',
        'angry': 'ang',
        'neutral': 'neu',
        'fear': 'sad',
        'surprise': 'neu',
    }
    
    # 遍历所有说话人
    for speaker_dir in sorted(dataset_root.iterdir()):
        if not speaker_dir.is_dir():
            continue
        
        speaker_name = speaker_dir.name
        
        # 遍历每个情绪文件夹
        for emotion_dir in sorted(speaker_dir.iterdir()):
            if not emotion_dir.is_dir():
                continue
            
            emotion_name = emotion_dir.name.lower()
            target_emotion = emotion_mapping.get(emotion_name, 'neu')
            
            # 遍历所有音频文件
            for audio_file in sorted(emotion_dir.glob('*.wav')):
                relative_path = audio_file.relative_to(dataset_root)
                labels_dict[str(relative_path)] = target_emotion
    
    # 保存为 JSON
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(labels_dict, f, ensure_ascii=False, indent=2)
    
    print(f"已生成标签映射文件: {output_path}")
    print(f"总共 {len(labels_dict)} 个样本")


def main():
    parser = argparse.ArgumentParser(description="生成 CASIA 数据集标签映射文件")
    parser.add_argument("--dataset-root", required=True, help="CASIA 数据集根路径")
    parser.add_argument("--output-file", default="casia_labels.json", help="输出标签文件")
    
    args = parser.parse_args()
    generate_label_manifest(args.dataset_root, args.output_file)


if __name__ == "__main__":
    main()
