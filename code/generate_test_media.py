#!/usr/bin/env python3
"""Generate synthetic test audio files and waveform videos for model testing."""

import argparse
import os
import subprocess
from pathlib import Path

import torch
import torchaudio


def ensure_dir(path: Path):
    path.mkdir(parents=True, exist_ok=True)


def save_waveform(waveform: torch.Tensor, sample_rate: int, output_path: Path):
    waveform = waveform.detach().cpu()
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    torchaudio.save(str(output_path), waveform, sample_rate)
    return output_path


def generate_sine(sample_rate: int, duration: float, frequency: float):
    t = torch.linspace(0, duration, int(sample_rate * duration), dtype=torch.float32)
    waveform = torch.sin(2 * torch.pi * frequency * t)
    return waveform.unsqueeze(0)


def generate_chirp(sample_rate: int, duration: float, start_freq: float, end_freq: float):
    t = torch.linspace(0, duration, int(sample_rate * duration), dtype=torch.float32)
    phase = 2 * torch.pi * (start_freq * t + 0.5 * (end_freq - start_freq) / duration * t ** 2)
    waveform = torch.sin(phase)
    return waveform.unsqueeze(0)


def generate_noise(sample_rate: int, duration: float):
    waveform = 0.2 * torch.randn(1, int(sample_rate * duration), dtype=torch.float32)
    return waveform


def run_ffmpeg(audio_path: Path, video_path: Path, resolution: str = "1280x720"):
    command = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(audio_path),
        "-filter_complex",
        f"[0:a]aformat=channel_layouts=stereo,showwaves=s={resolution}:mode=line:colors=White,format=yuv420p[v]",
        "-map",
        "[v]",
        "-map",
        "0:a",
        "-shortest",
        str(video_path),
    ]
    subprocess.run(command, check=True)
    return video_path


def build_audio_samples(audio_dir: Path, sample_rate: int):
    samples = []
    samples.append((
        audio_dir / "synthetic_sine_440Hz_3s.wav",
        generate_sine(sample_rate, 3.0, 440.0),
    ))
    samples.append((
        audio_dir / "synthetic_sine_660Hz_3s.wav",
        generate_sine(sample_rate, 3.0, 660.0),
    ))
    samples.append((
        audio_dir / "synthetic_chirp_3s.wav",
        generate_chirp(sample_rate, 3.0, 220.0, 880.0),
    ))
    samples.append((
        audio_dir / "synthetic_noise_3s.wav",
        generate_noise(sample_rate, 3.0),
    ))
    saved_paths = []
    for path, waveform in samples:
        save_waveform(waveform, sample_rate, path)
        saved_paths.append(path)
    return saved_paths


def collect_audio_files(audio_dir: Path, extra_audio: Path = None):
    files = []
    if extra_audio and extra_audio.exists():
        files.append(extra_audio)
    files.extend(sorted(audio_dir.glob("*.wav")))
    return files


def main():
    parser = argparse.ArgumentParser(description="Generate test audio assets.")
    parser.add_argument("--audio-dir", default="../audio/test_samples", help="Directory to save generated audio files.")
    parser.add_argument("--video-dir", default="../video/test_videos", help="Directory to save generated video files. Only used when --generate-video is set.")
    parser.add_argument("--sample-rate", type=int, default=16000, help="Sample rate for generated audio.")
    parser.add_argument("--existing-audio", default="../audio/test.wav", help="Existing audio file to include when generating assets.")
    parser.add_argument("--skip-audio", action="store_true", help="Skip synthetic audio generation.")
    parser.add_argument("--generate-video", action="store_true", help="Generate waveform videos for the audio files.")
    args = parser.parse_args()

    audio_dir = Path(args.audio_dir).resolve()
    ensure_dir(audio_dir)

    generated_audio = []
    if not args.skip_audio:
        generated_audio = build_audio_samples(audio_dir, args.sample_rate)
        print(f"生成音频样本: {len(generated_audio)} 个")

    existing_audio = Path(args.existing_audio).resolve()
    audio_files = collect_audio_files(audio_dir, extra_audio=existing_audio if existing_audio.exists() else None)

    if not audio_files:
        parser.error("未找到要生成音频文件，请检查 --audio-dir 或 --existing-audio")

    if not args.generate_video:
        print("已完成音频生成。默认不生成视频。如需视频，请使用 --generate-video。")
        print("输出目录:")
        print(f"  音频: {audio_dir}")
        return

    video_dir = Path(args.video_dir).resolve()
    ensure_dir(video_dir)

    created_videos = []
    for audio_path in audio_files:
        video_name = audio_path.stem + ".mp4"
        video_path = video_dir / video_name
        print(f"生成视频: {video_path.name}")
        try:
            run_ffmpeg(audio_path, video_path)
            created_videos.append(video_path)
        except subprocess.CalledProcessError as exc:
            print(f"生成视频失败: {audio_path.name} -> {exc}")
    print(f"生成视频文件: {len(created_videos)} 个")
    print("输出目录:")
    print(f"  音频: {audio_dir}")
    print(f"  视频: {video_dir}")


if __name__ == "__main__":
    main()
