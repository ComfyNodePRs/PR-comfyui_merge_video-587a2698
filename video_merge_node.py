import re
import os
import shutil
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional

import folder_paths
import torch
import torchaudio


SUBTITLE_PRESETS: Dict[str, Dict[str, str]] = {
    "classic_white": {
        "label": "Classic White",
        "style": (
            "FontName={font_name},FontSize={font_size},Bold=1,Alignment=2,"
            "PrimaryColour=&H00FFFFFF,OutlineColour=&H00000000,BackColour=&H64000000,"
            "BorderStyle=1,Outline=2.8,Shadow=0.8,MarginV=34"
        ),
    },
    "short_video_yellow": {
        "label": "Short Video Yellow",
        "style": (
            "FontName={font_name},FontSize={font_size},Bold=1,Alignment=2,"
            "PrimaryColour=&H0000D7FF,OutlineColour=&H00000000,BackColour=&H5A000000,"
            "BorderStyle=1,Outline=3.4,Shadow=0.5,MarginV=44"
        ),
    },
    "cinematic_box": {
        "label": "Cinematic Box",
        "style": (
            "FontName={font_name},FontSize={font_size},Bold=0,Alignment=2,"
            "PrimaryColour=&H00F6F6F6,OutlineColour=&H00121212,BackColour=&H8C101010,"
            "BorderStyle=3,Outline=1.2,Shadow=0,MarginL=80,MarginR=80,MarginV=48"
        ),
    },
    "news_blue": {
        "label": "News Blue",
        "style": (
            "FontName={font_name},FontSize={font_size},Bold=1,Alignment=2,"
            "PrimaryColour=&H00FFFFFF,OutlineColour=&H00663300,BackColour=&H8C7A4A12,"
            "BorderStyle=3,Outline=1.0,Shadow=0,MarginL=72,MarginR=72,MarginV=38"
        ),
    },
    "minimal_clean": {
        "label": "Minimal Clean",
        "style": (
            "FontName={font_name},FontSize={font_size},Bold=0,Alignment=2,"
            "PrimaryColour=&H00FFFFFF,OutlineColour=&H00303030,BackColour=&H28000000,"
            "BorderStyle=1,Outline=1.4,Shadow=0.3,MarginV=30"
        ),
    },
    "karaoke_glow": {
        "label": "Karaoke Glow",
        "style": (
            "FontName={font_name},FontSize={font_size},Bold=1,Alignment=2,"
            "PrimaryColour=&H0098FFFE,OutlineColour=&H002B2038,BackColour=&H50000000,"
            "BorderStyle=1,Outline=2.2,Shadow=1.4,MarginV=40"
        ),
    },
}

SRT_BLOCK_RE = re.compile(
    r"\d+\s*\n"
    r"\d{2}:\d{2}:\d{2},\d{3}\s*-->\s*\d{2}:\d{2}:\d{2},\d{3}\s*\n"
    r".+",
    re.DOTALL,
)


FFMPEG_ENV_VARS = ("COMFYUI_FFMPEG", "FFMPEG")


def _resolve_binary_search_roots() -> tuple[Path, ...]:
    current_file = Path(__file__).resolve()
    parents = list(current_file.parents)
    roots: list[Path] = [current_file.parent]
    if len(parents) > 0:
        roots.append(parents[0])
    if len(parents) > 1:
        roots.append(parents[1])
    if len(parents) > 2:
        roots.append(parents[2])
    if len(parents) > 3:
        roots.append(parents[3])

    unique_roots: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if root not in seen:
            seen.add(root)
            unique_roots.append(root)
    return tuple(unique_roots)


def _iter_binary_candidate_paths(name: str) -> tuple[Path, ...]:
    executable_name = f"{name}.exe" if os.name == "nt" and not name.lower().endswith(".exe") else name
    relative_candidates = (
        Path(executable_name),
        Path("bin") / executable_name,
        Path(name) / executable_name,
        Path(name) / "bin" / executable_name,
        Path("tools") / name / executable_name,
        Path("tools") / name / "bin" / executable_name,
    )
    wildcard_patterns = (
        f"{name}*/{executable_name}",
        f"{name}*/bin/{executable_name}",
        f"tools/{name}*/{executable_name}",
        f"tools/{name}*/bin/{executable_name}",
    )

    candidates: list[Path] = []
    for root in _resolve_binary_search_roots():
        for relative_path in relative_candidates:
            candidate = root / relative_path
            if candidate.is_file():
                candidates.append(candidate)
        for pattern in wildcard_patterns:
            candidates.extend(path for path in root.glob(pattern) if path.is_file())

    unique_candidates: list[Path] = []
    seen: set[Path] = set()
    for candidate in candidates:
        resolved = candidate.resolve()
        if resolved not in seen:
            seen.add(resolved)
            unique_candidates.append(resolved)
    return tuple(unique_candidates)


@lru_cache(maxsize=None)
def _require_binary(name: str) -> str:
    env_names = FFMPEG_ENV_VARS if name == "ffmpeg" else (name.upper(),)
    for env_var in env_names:
        raw_value = os.environ.get(env_var, "").strip()
        if not raw_value:
            continue
        env_path = Path(raw_value.strip('"')).expanduser()
        if env_path.is_file():
            return str(env_path.resolve())
        resolved = shutil.which(raw_value)
        if resolved:
            return resolved

    if name == "ffmpeg":
        try:
            from imageio_ffmpeg import get_ffmpeg_exe

            imageio_ffmpeg = get_ffmpeg_exe()
        except Exception:
            imageio_ffmpeg = ""
        if imageio_ffmpeg and Path(imageio_ffmpeg).is_file():
            return imageio_ffmpeg

    binary = shutil.which(name)
    if binary:
        return binary

    for candidate in _iter_binary_candidate_paths(name):
        return str(candidate)

    searched_roots = ", ".join(str(path) for path in _resolve_binary_search_roots())
    raise FileNotFoundError(
        f"'{name}' was not found in PATH or portable search locations. "
        f"Set COMFYUI_FFMPEG/FFMPEG, place {name}.exe under the portable folder, or install it system-wide. "
        f"Searched: {searched_roots}"
    )


def _filter_path(path: Path) -> str:
    text = path.resolve().as_posix()
    return (
        text.replace("\\", "/")
        .replace(":", "\\:")
        .replace("'", "\\'")
        .replace("[", "\\[")
        .replace("]", "\\]")
        .replace(",", "\\,")
        .replace(";", "\\;")
    )


def _validate_images(images: torch.Tensor) -> torch.Tensor:
    if not isinstance(images, torch.Tensor):
        raise TypeError("video_frames must be a ComfyUI IMAGE tensor.")
    if images.ndim != 4:
        raise ValueError(
            f"video_frames must have shape [frames, height, width, channels], got {tuple(images.shape)}"
        )
    if images.shape[0] < 1:
        raise ValueError("video_frames must contain at least 1 frame.")
    if images.shape[-1] != 3:
        raise ValueError("video_frames must be RGB images with 3 channels.")
    return images.detach().cpu()


def _validate_srt_text(srt_text: str) -> str:
    cleaned = srt_text.strip().replace("\r\n", "\n").replace("\r", "\n")
    if not cleaned:
        raise ValueError("srt_text cannot be empty.")
    if "-->" not in cleaned or not SRT_BLOCK_RE.search(cleaned):
        raise ValueError("srt_text must be valid SRT content.")
    return cleaned + "\n"


def _style_string(preset_name: str, font_name: str, font_size: int) -> str:
    preset = SUBTITLE_PRESETS.get(preset_name)
    if not preset:
        options = ", ".join(sorted(SUBTITLE_PRESETS))
        raise ValueError(f"Unsupported subtitle preset '{preset_name}'. Available presets: {options}")

    safe_font_name = font_name.replace("'", "")
    return preset["style"].format(font_name=safe_font_name, font_size=font_size)


def _subtitle_filter(srt_path: Path, preset_name: str, font_name: str, font_size: int) -> str:
    style = _style_string(preset_name, font_name, font_size)
    return f"subtitles='{_filter_path(srt_path)}':force_style='{style}'"


def _audio_tensor_to_stereo(audio: Optional[dict], fallback_sample_rate: int) -> tuple[Optional[torch.Tensor], int]:
    if audio is None:
        return None, fallback_sample_rate

    waveform = audio["waveform"]
    sample_rate = int(audio["sample_rate"])

    if waveform.ndim == 3:
        waveform = waveform[0]
    elif waveform.ndim != 2:
        raise ValueError(f"Unsupported audio waveform shape: {tuple(waveform.shape)}")

    waveform = waveform.detach().cpu()

    if waveform.shape[0] == 1:
        waveform = waveform.repeat(2, 1)
    elif waveform.shape[0] > 2:
        waveform = waveform[:2]

    return waveform, sample_rate


def _audio_filter(
    duration: float,
    voice_input_index: Optional[int],
    bgm_input_index: Optional[int],
    voice_volume: float,
    bgm_volume: float,
    sample_rate: int = 48000,
) -> str:
    duration_text = f"{duration:.6f}"
    sections: List[str] = []

    if voice_input_index is None:
        sections.append(
            f"anullsrc=r={sample_rate}:cl=stereo,atrim=0:{duration_text},asetpts=N/SR/TB[voice]"
        )
    else:
        sections.append(
            f"[{voice_input_index}:a]aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo,"
            f"aresample={sample_rate}:async=0,apad,atrim=0:{duration_text},"
            f"volume={voice_volume},asetpts=N/SR/TB[voice]"
        )

    if bgm_input_index is None:
        sections.append(
            f"anullsrc=r={sample_rate}:cl=stereo,atrim=0:{duration_text},asetpts=N/SR/TB[bgm]"
        )
    else:
        sections.append(
            f"[{bgm_input_index}:a]aformat=sample_fmts=fltp:sample_rates={sample_rate}:channel_layouts=stereo,"
            f"aresample={sample_rate}:async=0,apad,atrim=0:{duration_text},"
            f"volume={bgm_volume},asetpts=N/SR/TB[bgm]"
        )

    sections.append(
        f"[voice][bgm]amix=inputs=2:duration=longest,"
        f"atrim=0:{duration_text},alimiter=limit=0.95:level=disabled[mixed]"
    )
    return ";".join(sections)


def _frame_bytes(image: torch.Tensor) -> bytes:
    return torch.clamp((image * 255.0).round(), 0, 255).to(torch.uint8).contiguous().numpy().tobytes()


def _video_codec_output_args(video_codec: str, crf: int, encoder_preset: str) -> List[str]:
    args: List[str] = ["-c:v", video_codec]
    if video_codec.strip().lower() in {"libx264", "libx265"}:
        args.extend(["-preset", encoder_preset, "-crf", str(crf)])
    else:
        args.extend(["-crf", str(crf)])
    return args


def _encode_video_stream(ffmpeg_cmd: List[str], images: torch.Tensor) -> None:
    process = subprocess.Popen(
        ffmpeg_cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )

    try:
        assert process.stdin is not None
        for image in images:
            process.stdin.write(_frame_bytes(image))
        process.stdin.close()
        stderr = process.stderr.read().decode("utf-8", errors="replace")
        return_code = process.wait()
    except Exception as exc:
        try:
            if process.stdin is not None and not process.stdin.closed:
                process.stdin.close()
        except Exception:
            pass
        if process.poll() is None:
            process.kill()
        stderr = process.stderr.read().decode("utf-8", errors="replace") if process.stderr is not None else ""
        process.wait()
        raise RuntimeError(
            "ffmpeg merge failed while streaming frames.\n"
            f"Command: {' '.join(ffmpeg_cmd)}\n"
            f"stderr: {stderr.strip()}\n"
            f"cause: {exc}"
        ) from exc

    if return_code != 0:
        raise RuntimeError(
            "ffmpeg merge failed.\n"
            f"Command: {' '.join(ffmpeg_cmd)}\n"
            f"stderr: {stderr.strip()}"
        )


def _run_ffmpeg_command(ffmpeg_cmd: List[str], error_prefix: str) -> None:
    process = subprocess.run(
        ffmpeg_cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
    )
    if process.returncode != 0:
        raise RuntimeError(
            f"{error_prefix}\n"
            f"Command: {' '.join(ffmpeg_cmd)}\n"
            f"stderr: {process.stderr.strip()}"
        )


def _frame_dimensions(images: torch.Tensor) -> tuple[int, int, int]:
    frame_count, height, width, _ = images.shape
    return frame_count, width, height


def _save_audio_to_temp(audio: Optional[dict], file_path: Path, fallback_sample_rate: int = 48000) -> Optional[Path]:
    waveform, sample_rate = _audio_tensor_to_stereo(audio, fallback_sample_rate)
    if waveform is None:
        return None

    torchaudio.save(str(file_path), waveform, sample_rate=sample_rate)
    return file_path


def _build_output_path(filename_prefix: str, width: int, height: int) -> tuple[Path, str, str]:
    output_dir = folder_paths.get_output_directory()
    full_output_folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
        filename_prefix,
        output_dir,
        width,
        height,
    )
    file_name = f"{filename}_{counter:05}_.mp4"
    return Path(full_output_folder) / file_name, file_name, subfolder


class VideoMergeNode:
    CATEGORY = "video/audio"
    FUNCTION = "merge"
    RETURN_TYPES = ("STRING", "VHS_FILENAMES")
    RETURN_NAMES = ("output_video_path", "Filenames")
    OUTPUT_NODE = True

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_frames": ("IMAGE",),
                "voice_audio": ("AUDIO",),
                "background_audio": ("AUDIO",),
                "srt_text": (
                    "STRING",
                    {
                        "default": "1\n00:00:00,000 --> 00:00:02,000\n示例字幕",
                        "multiline": True,
                    },
                ),
                "fps": ("FLOAT", {"default": 25.0, "min": 1.0, "max": 120.0, "step": 0.1}),
                "subtitle_style": (tuple(SUBTITLE_PRESETS.keys()), {"default": "classic_white"}),
            },
            "optional": {
                "filename_prefix": ("STRING", {"default": "MergeVideo"}),
                "font_name": ("STRING", {"default": "Microsoft YaHei"}),
                "font_size": ("INT", {"default": 0, "min": 0, "max": 200}),
                "voice_volume": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05}),
                "bgm_volume": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 4.0, "step": 0.05}),
                "video_codec": ("STRING", {"default": "libx264"}),
                "audio_codec": ("STRING", {"default": "aac"}),
                "encoder_preset": ("STRING", {"default": "veryfast"}),
                "audio_bitrate_k": ("INT", {"default": 192, "min": 64, "max": 512, "step": 16}),
                "crf": ("INT", {"default": 18, "min": 0, "max": 51}),
            },
        }

    @classmethod
    def IS_CHANGED(cls, **kwargs):
        return float("nan")

    def merge(
        self,
        video_frames,
        voice_audio,
        background_audio,
        srt_text,
        fps,
        subtitle_style,
        filename_prefix="MergeVideo",
        font_name="Microsoft YaHei",
        font_size=0,
        voice_volume=1.0,
        bgm_volume=0.35,
        video_codec="libx264",
        audio_codec="aac",
        encoder_preset="veryfast",
        audio_bitrate_k=192,
        crf=18,
    ):
        ffmpeg = _require_binary("ffmpeg")
        images = _validate_images(video_frames)
        srt_content = _validate_srt_text(srt_text)
        output_sample_rate = 48000

        with tempfile.TemporaryDirectory(prefix="comfy_merge_video_") as temp_dir:
            temp_path = Path(temp_dir)
            frame_count, width, height = _frame_dimensions(images)
            duration = frame_count / float(fps)
            computed_font_size = font_size or max(26, round(height * 0.046))
            video_only_path = temp_path / "video_only.mp4"

            subtitle_path = temp_path / "subtitles.srt"
            subtitle_path.write_text(srt_content, encoding="utf-8")

            voice_path = _save_audio_to_temp(voice_audio, temp_path / "voice.wav")
            bgm_path = _save_audio_to_temp(background_audio, temp_path / "bgm.wav")

            output_path, output_file, subfolder = _build_output_path(filename_prefix, width, height)

            video_command: List[str] = [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "rgb24",
                "-s",
                f"{width}x{height}",
                "-r",
                f"{fps:.6f}",
                "-i",
                "-",
                "-vf",
                _subtitle_filter(subtitle_path, subtitle_style, font_name, computed_font_size),
                "-an",
            ]
            video_command.extend(_video_codec_output_args(video_codec, crf, encoder_preset))
            video_command.extend(
                [
                    "-pix_fmt",
                    "yuv420p",
                    "-frames:v",
                    str(frame_count),
                    str(video_only_path),
                ]
            )
            _encode_video_stream(video_command, images)

            command: List[str] = [
                ffmpeg,
                "-y",
                "-v",
                "error",
                "-i",
                str(video_only_path),
            ]

            voice_index: Optional[int] = None
            bgm_index: Optional[int] = None

            if voice_path is not None:
                voice_index = 1
                command.extend(["-i", str(voice_path)])

            if bgm_path is not None:
                bgm_index = 2 if voice_path is not None else 1
                command.extend(["-i", str(bgm_path)])

            command.extend(
                [
                    "-filter_complex",
                    _audio_filter(
                        duration,
                        voice_index,
                        bgm_index,
                        voice_volume,
                        bgm_volume,
                        sample_rate=output_sample_rate,
                    ),
                    "-map",
                    "0:v:0",
                    "-map",
                    "[mixed]",
                    "-c:v",
                    "copy",
                ]
            )

            command.extend(
                [
                    "-c:a",
                    audio_codec,
                    "-b:a",
                    f"{audio_bitrate_k}k",
                    "-ar",
                    str(output_sample_rate),
                    "-ac",
                    "2",
                    "-movflags",
                    "+faststart",
                    str(output_path),
                ]
            )

            _run_ffmpeg_command(command, "ffmpeg audio mux failed.")

        preview = {
            "filename": output_file,
            "subfolder": subfolder,
            "type": "output",
            "format": "video/mp4",
            "fullpath": str(output_path),
            "frame_rate": fps,
        }
        vhs_filenames = (True, [str(output_path)])

        return {
            "ui": {
                "video": [preview],
                "gifs": [preview],
            },
            "result": (str(output_path), vhs_filenames),
        }


NODE_CLASS_MAPPINGS = {
    "VideoMergeNode": VideoMergeNode,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "VideoMergeNode": "Video Merge Node",
}
