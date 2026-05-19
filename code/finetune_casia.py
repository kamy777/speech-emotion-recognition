#!/usr/bin/env python3
"""
针对 CASIA 中文情感语料库的模型微调脚本
使用预训练的 Wav2Vec2 + 微调分类头
"""

import os
import sys
import argparse
import json
from pathlib import Path
from tqdm import tqdm
import numpy as np

import torch
import torch.nn as nn
import torchaudio
from torch.utils.data import Dataset, DataLoader
from torch.optim import Adam
from transformers import Wav2Vec2Model

# 配置
SAMPLE_RATE = 16000
NUM_CLASSES = 4  # hap, sad, ang, neu
BATCH_SIZE = 16
LEARNING_RATE = 1e-3
NUM_EPOCHS = 20
WARMUP_STEPS = 500

# 标签映射（CASIA 6 类 -> 目标 4 类）
EMOTION_MAPPING = {
    'happy': 'hap',
    'sad': 'sad',
    'angry': 'ang',
    'neutral': 'neu',
    'fear': 'sad',      # 恐惧映射到悲伤
    'surprise': 'neu',  # 惊讶映射到中性
}

LABEL_TO_IDX = {
    'hap': 0,
    'sad': 1,
    'ang': 2,
    'neu': 3,
}

IDX_TO_LABEL = {v: k for k, v in LABEL_TO_IDX.items()}


class CASIADataset(Dataset):
    """CASIA 数据集加载器"""
    
    def __init__(self, dataset_root: Path, split: str = 'train', test_size: float = 0.2, seed: int = 42):
        """
        Args:
            dataset_root: CASIA 数据集根目录
            split: 'train' 或 'test'
            test_size: 测试集比例
            seed: 随机种子
        """
        self.dataset_root = Path(dataset_root)
        self.split = split
        self.test_size = test_size
        self.seed = seed
        self.audio_files = []
        self.labels = []
        
        self._load_dataset()
    
    def _load_dataset(self):
        """加载数据集文件 - 支持 CASIA 结构: speaker/emotion/wav"""
        np.random.seed(self.seed)
        
        # 遍历所有说话人
        for speaker_folder in sorted(self.dataset_root.glob('*/')):
            if not speaker_folder.is_dir():
                continue
            
            speaker_name = speaker_folder.name.lower()
            if speaker_name.startswith('_'):  # 跳过系统文件夹
                continue
            
            # 遍历每个说话人下的情绪文件夹
            for emotion_folder in sorted(speaker_folder.glob('*/')):
                if not emotion_folder.is_dir():
                    continue
                
                emotion_name = emotion_folder.name.lower()
                
                # 获取所有 wav 文件
                wav_files = sorted(emotion_folder.glob('*.wav'))
                if len(wav_files) > 0:
                    print(f"找到 {speaker_name}/{emotion_name}: {len(wav_files)} 个样本")
                
                # 随机分割
                if len(wav_files) > 0:
                    indices = np.arange(len(wav_files))
                    np.random.shuffle(indices)
                    split_point = int(len(wav_files) * (1 - self.test_size))
                    
                    if self.split == 'train':
                        selected_indices = indices[:split_point]
                    else:
                        selected_indices = indices[split_point:]
                    
                    for idx in selected_indices:
                        audio_path = wav_files[idx]
                        # 映射到目标标签
                        target_label = EMOTION_MAPPING.get(emotion_name, 'neu')
                        self.audio_files.append(audio_path)
                        self.labels.append(target_label)
        
        print(f"{self.split.upper()} 集合加载完成: {len(self.audio_files)} 个样本")
        
        # 统计标签分布
        label_counts = {}
        for label in self.labels:
            label_counts[label] = label_counts.get(label, 0) + 1
        print(f"标签分布: {label_counts}")
    
    def __len__(self):
        return len(self.audio_files)
    
    def __getitem__(self, idx):
        audio_path = self.audio_files[idx]
        label_str = self.labels[idx]
        label_idx = LABEL_TO_IDX[label_str]
        
        # 加载音频
        try:
            waveform, sr = torchaudio.load(str(audio_path))
            
            # 多声道转单声道
            if waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            
            # 重采样
            if sr != SAMPLE_RATE:
                resampler = torchaudio.transforms.Resample(sr, SAMPLE_RATE)
                waveform = resampler(waveform)
            
            # 归一化
            waveform = waveform.squeeze(0)
            if waveform.max() > 0:
                waveform = waveform / (waveform.max() + 1e-8)
            
            return {
                'waveform': waveform,
                'label': torch.tensor(label_idx, dtype=torch.long),
                'audio_path': str(audio_path),
            }
        except Exception as e:
            print(f"加载失败 {audio_path}: {e}")
            # 返回空样本，会被 DataLoader 跳过
            return None


class EmotionClassifier(nn.Module):
    """情感分类模型"""
    
    def __init__(self, wav2vec2_path: str, num_classes: int = 4, finetune_wav2vec: bool = False):
        super().__init__()
        self.wav2vec2 = Wav2Vec2Model.from_pretrained(wav2vec2_path, local_files_only=True)
        
        # 控制是否微调 Wav2Vec2
        if not finetune_wav2vec:
            for param in self.wav2vec2.parameters():
                param.requires_grad = False
        else:
            # 只微调最后几层
            for param in self.wav2vec2.parameters():
                param.requires_grad = False
            # 解冻最后 2 个 transformer 层
            for layer in self.wav2vec2.encoder.layers[-2:]:
                for param in layer.parameters():
                    param.requires_grad = True
        
        # 分类头
        self.dropout = nn.Dropout(0.3)
        self.classifier = nn.Linear(768, num_classes)
        
    def forward(self, waveform):
        with torch.no_grad() if not self.wav2vec2.training else torch.enable_grad():
            outputs = self.wav2vec2(waveform)
        hidden_states = outputs.last_hidden_state
        pooled = hidden_states.mean(dim=1)
        logits = self.classifier(self.dropout(pooled))
        return logits


def collate_fn(batch):
    """自定义 collate 函数，处理可变长度的音频"""
    # 过滤掉加载失败的样本
    batch = [item for item in batch if item is not None]
    if len(batch) == 0:
        return None
    
    # 对齐音频长度
    max_len = max(item['waveform'].shape[0] for item in batch)
    
    waveforms = []
    labels = []
    for item in batch:
        wf = item['waveform']
        # 进行补零或截断
        if wf.shape[0] < max_len:
            wf = torch.nn.functional.pad(wf, (0, max_len - wf.shape[0]))
        else:
            wf = wf[:max_len]
        waveforms.append(wf)
        labels.append(item['label'])
    
    return {
        'waveform': torch.stack(waveforms),
        'label': torch.stack(labels),
    }


def train_epoch(model, train_loader, optimizer, device, epoch):
    """训练一个 epoch"""
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    
    progress_bar = tqdm(train_loader, desc=f"Epoch {epoch}")
    for batch in progress_bar:
        if batch is None:
            continue
        
        waveforms = batch['waveform'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        logits = model(waveforms)
        loss = nn.CrossEntropyLoss()(logits, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        
        total_loss += loss.item()
        pred = logits.argmax(dim=1)
        correct += (pred == labels).sum().item()
        total += labels.size(0)
        
        progress_bar.set_postfix({
            'loss': total_loss / (total // BATCH_SIZE + 1),
            'acc': correct / total if total > 0 else 0
        })
    
    return total_loss / len(train_loader), correct / total if total > 0 else 0


def eval_epoch(model, eval_loader, device):
    """评估模型"""
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for batch in tqdm(eval_loader, desc="Evaluating"):
            if batch is None:
                continue
            
            waveforms = batch['waveform'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(waveforms)
            loss = nn.CrossEntropyLoss()(logits, labels)
            
            total_loss += loss.item()
            pred = logits.argmax(dim=1)
            correct += (pred == labels).sum().item()
            total += labels.size(0)
    
    accuracy = correct / total if total > 0 else 0
    avg_loss = total_loss / len(eval_loader)
    
    return avg_loss, accuracy


def main():
    parser = argparse.ArgumentParser(description="CASIA 数据集模型微调")
    parser.add_argument("--dataset-dir", required=True, help="CASIA 数据集路径")
    parser.add_argument("--output-dir", default="./finetuned_model", help="微调模型保存路径")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE, help="批大小")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS, help="训练 epoch 数")
    parser.add_argument("--lr", type=float, default=LEARNING_RATE, help="学习率")
    parser.add_argument("--finetune-wav2vec", action="store_true", help="是否微调 Wav2Vec2 的部分层")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="设备")
    
    args = parser.parse_args()
    
    print(f"使用设备: {args.device}")
    
    # 准备数据集
    dataset_root = Path(args.dataset_dir).resolve()
    if not dataset_root.exists():
        raise FileNotFoundError(f"数据集路径不存在: {dataset_root}")
    
    print(f"加载数据集: {dataset_root}")
    train_dataset = CASIADataset(dataset_root, split='train')
    eval_dataset = CASIADataset(dataset_root, split='test', seed=42)
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4
    )
    eval_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4
    )
    
    # 准备模型
    wav2vec2_path = os.path.join(
        os.path.dirname(__file__),
        "wav2vec2_checkpoints/models--facebook--wav2vec2-base/snapshots/0b5b8e868dd84f03fd87d01f9c4ff0f080fecfe8"
    )
    
    model = EmotionClassifier(wav2vec2_path, num_classes=NUM_CLASSES, finetune_wav2vec=args.finetune_wav2vec)
    model.to(args.device)
    
    # 优化器
    params_to_train = [p for p in model.parameters() if p.requires_grad]
    optimizer = Adam(params_to_train, lr=args.lr)
    
    # 输出目录
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # 训练循环
    best_eval_acc = 0
    history = {
        'train_loss': [],
        'train_acc': [],
        'eval_loss': [],
        'eval_acc': [],
    }
    
    for epoch in range(args.epochs):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, args.device, epoch + 1)
        eval_loss, eval_acc = eval_epoch(model, eval_loader, args.device)
        
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['eval_loss'].append(eval_loss)
        history['eval_acc'].append(eval_acc)
        
        print(f"\nEpoch {epoch + 1}/{args.epochs}")
        print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
        print(f"Eval Loss: {eval_loss:.4f}, Eval Acc: {eval_acc:.4f}")
        
        # 保存最优模型
        if eval_acc > best_eval_acc:
            best_eval_acc = eval_acc
            model_path = output_dir / "best_model.pt"
            torch.save(model.state_dict(), model_path)
            print(f"保存最优模型: {model_path}")
    
    # 保存最终模型
    final_model_path = output_dir / "final_model.pt"
    torch.save(model.state_dict(), final_model_path)
    print(f"保存最终模型: {final_model_path}")
    
    # 保存训练历史
    history_path = output_dir / "history.json"
    with open(history_path, 'w') as f:
        json.dump(history, f, indent=2)
    print(f"保存训练历史: {history_path}")
    
    # 保存配置
    config_path = output_dir / "config.json"
    config = {
        'dataset_root': str(dataset_root),
        'num_classes': NUM_CLASSES,
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.lr,
        'finetune_wav2vec': args.finetune_wav2vec,
        'best_eval_acc': best_eval_acc,
    }
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"保存配置: {config_path}")


if __name__ == "__main__":
    main()
