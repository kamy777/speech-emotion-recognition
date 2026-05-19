#!/usr/bin/env python3
"""Batch test real voice audio files using code/ser.py with label normalization support."""

import argparse
import csv
import json
import subprocess
from pathlib import Path
import sys
import re

VALID_EXTENSIONS = (".wav", ".flac", ".mp3", ".m4a", ".ogg")


def map_external_label(external_label: str) -> str:
    """将外部数据集标签统一映射到4类体系 (hap/sad/ang/neu)"""
    external_label = str(external_label).lower().strip()
    label_mapping = {
        # 喜悦/快乐映射
        '喜悦': 'hap', '快乐': 'hap', '喜': 'hap', '高兴': 'hap',
        'happy': 'hap', 'joy': 'hap', 'hap': 'hap', 'hap_': 'hap',
        # 悲伤映射
        '悲伤': 'sad', '哀': 'sad', '难过': 'sad', '恐惧': 'sad',
        '沮丧': 'sad', '失落': 'sad', 'sad': 'sad', 'sadness': 'sad', 'sad_': 'sad',
        # 愤怒/厌恶映射
        '愤怒': 'ang', '怒': 'ang', '厌恶': 'ang', '生气': 'ang',
        'angry': 'ang', 'anger': 'ang', 'disgust': 'ang', 'ang': 'ang', 'ang_': 'ang',
        # 平静/中性映射（包括惊讶）
        '平静': 'neu', '中性': 'neu', '惊讶': 'neu', '正常': 'neu',
        'neutral': 'neu', 'surprise': 'neu', 'neu': 'neu', 'neu_': 'neu',
    }
    return label_mapping.get(external_label, 'neu')


def collect_audio_files(input_dir: Path, extensions):
    files = []
    for ext in extensions:
        files.extend(sorted(input_dir.rglob(f"*{ext}")))
    return sorted(files)


def load_ground_truth_labels(label_file: Path) -> dict:
    """
    从标签文件中加载真实标签。支持格式:
    - CSV: audio_path,emotion（第一行为表头）
    - JSON: {"audio_path": "emotion", ...}
    - 文本: 每行 "audio_path emotion"
    """
    labels_dict = {}
    if not label_file.exists():
        print(f"警告: 标签文件不存在 {label_file}")
        return labels_dict
    
    try:
        if label_file.suffix == ".csv":
            with open(label_file, 'r', encoding='utf-8') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    # 兼容多种列名
                    audio_path = row.get('audio_path') or row.get('path') or row.get('file')
                    emotion = row.get('emotion') or row.get('label') or row.get('category')
                    if audio_path and emotion:
                        labels_dict[audio_path] = emotion
        elif label_file.suffix == ".json":
            with open(label_file, 'r', encoding='utf-8') as f:
                labels_dict = json.load(f)
        else:
            # 纯文本格式
            with open(label_file, 'r', encoding='utf-8') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) >= 2:
                        labels_dict[parts[0]] = ' '.join(parts[1:])
    except Exception as e:
        print(f"警告: 加载标签文件失败 {label_file}: {e}")
    
    print(f"已加载 {len(labels_dict)} 个标签")
    return labels_dict


def extract_label_from_filename(audio_path: Path) -> str:
    """
    从文件名提取标签。支持格式:
    - happy_001.wav → happy
    - hap_001_speaker.wav → hap
    - 快乐_001.wav → 快乐
    """
    stem = audio_path.stem
    # 尝试提取下划线前的部分
    match = re.match(r'([a-z_\u4e00-\u9fff]+?)_', stem)
    if match:
        return match.group(1)
    return None


def find_label_for_audio(audio_path: Path, labels_dict: dict, label_from_filename: bool) -> str:
    """查找音频对应的真实标签"""
    # 方式1: 从标签字典查找（支持相对路径和绝对路径）
    for key, label in labels_dict.items():
        if Path(key).name == audio_path.name or str(audio_path).endswith(key.lstrip('./')):
            return label
    
    # 方式2: 从文件名提取
    if label_from_filename:
        extracted = extract_label_from_filename(audio_path)
        if extracted:
            return extracted
    
    return None


def run_ser(audio_path: Path, python_executable: str):
    cmd = [python_executable, str(Path(__file__).parent / "ser.py"), "--audio", str(audio_path)]
    result = subprocess.run(cmd, capture_output=True, text=True)
    return result.returncode, result.stdout.strip(), result.stderr.strip()


def parse_result(stdout: str):
    lines = [line.strip() for line in stdout.splitlines() if line.strip()]
    res = {"情绪": "", "治愈文案": "", "Logits": ""}
    for line in lines:
        if line.startswith("预测情绪:"):
            res["情绪"] = line.split("预测情绪:", 1)[1].strip()
        elif line.startswith("对应治愈文案:"):
            res["治愈文案"] = line.split("对应治愈文案:", 1)[1].strip()
        elif line.startswith("Logits:"):
            res["Logits"] = line.split("Logits:", 1)[1].strip()
    return res


def main():
    parser = argparse.ArgumentParser(description="批量测试音频文件，支持标签转换和中文数据集处理。")
    parser.add_argument("--input-dir", required=True, help="真实音频目录，例如 ./audio/datasets/ESD/zh")
    parser.add_argument("--output-csv", default="batch_test_results.csv", help="输出结果 CSV 文件路径")
    parser.add_argument("--extensions", default=",".join(ext.lstrip('.') for ext in VALID_EXTENSIONS), 
                       help="要包含的音频扩展名，逗号分隔")
    parser.add_argument("--label-file", type=str, help="真实标签文件路径 (CSV/JSON/TXT)，用于评估精度")
    parser.add_argument("--label-from-filename", action="store_true", 
                       help="从文件名提取标签，例如 happy_001.wav 中的 happy")
    args = parser.parse_args()

    input_dir = Path(args.input_dir).expanduser().resolve()
    if not input_dir.exists() or not input_dir.is_dir():
        raise SystemExit(f"输入目录不存在或不是目录: {input_dir}")

    extensions = [f".{ext.strip().lstrip('.')}" for ext in args.extensions.split(",") if ext.strip()]
    audio_files = collect_audio_files(input_dir, extensions)
    if not audio_files:
        raise SystemExit(f"未找到匹配音频文件: {extensions} in {input_dir}")

    # 加载真实标签（如果提供）
    labels_dict = {}
    if args.label_file:
        label_file = Path(args.label_file).expanduser().resolve()
        labels_dict = load_ground_truth_labels(label_file)

    output_csv = Path(args.output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)

    # CSV 列名：支持真实标签和标准化标签
    fieldnames = ["audio_path", "status", "ground_truth_label", "normalized_label", 
                  "predicted_emotion", "healing_text", "logits", "stdout", "stderr"]
    
    correct_count = 0
    total_count = 0

    with output_csv.open("w", encoding="utf-8", newline="") as csvfile:
        writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
        writer.writeheader()

        for audio_path in audio_files:
            print(f"处理: {audio_path}")
            returncode, stdout, stderr = run_ser(audio_path, sys.executable)
            
            # 查找真实标签
            ground_truth = find_label_for_audio(audio_path, labels_dict, args.label_from_filename)
            normalized_label = map_external_label(ground_truth) if ground_truth else ""
            
            if returncode != 0:
                print(f"  失败: {stderr or '未知错误'}")
                writer.writerow({
                    "audio_path": str(audio_path),
                    "status": "failed",
                    "ground_truth_label": ground_truth or "",
                    "normalized_label": normalized_label,
                    "predicted_emotion": "",
                    "healing_text": "",
                    "logits": "",
                    "stdout": stdout,
                    "stderr": stderr,
                })
                continue

            parsed = parse_result(stdout)
            predicted = parsed.get("情绪", "")
            
            # 计算精度
            if normalized_label and predicted:
                # 将预测的情绪标签映射到标准化标签进行比较
                if (predicted == '快乐' or predicted == 'happy') and normalized_label == 'hap':
                    correct_count += 1
                    total_count += 1
                elif (predicted == '悲伤' or predicted == 'sad') and normalized_label == 'sad':
                    correct_count += 1
                    total_count += 1
                elif (predicted == '愤怒' or predicted == 'angry') and normalized_label == 'ang':
                    correct_count += 1
                    total_count += 1
                elif (predicted == '中性' or predicted == 'neutral') and normalized_label == 'neu':
                    correct_count += 1
                    total_count += 1
                else:
                    total_count += 1
            elif normalized_label:
                total_count += 1
            
            writer.writerow({
                "audio_path": str(audio_path),
                "status": "ok",
                "ground_truth_label": ground_truth or "",
                "normalized_label": normalized_label,
                "predicted_emotion": predicted,
                "healing_text": parsed.get("治愈文案", ""),
                "logits": parsed.get("Logits", ""),
                "stdout": stdout,
                "stderr": stderr,
            })

    print(f"\n批量测试完成，结果已写入: {output_csv}")
    if total_count > 0:
        accuracy = (correct_count / total_count) * 100
        print(f"精度: {correct_count}/{total_count} = {accuracy:.2f}%")


if __name__ == "__main__":
    main()
