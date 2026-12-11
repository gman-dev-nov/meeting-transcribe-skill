#!/usr/bin/env python3
"""
Longform-транскрипция через GigaAM без HF-токена.

GigaAM 1.0 использует встроенный GigaAM VAD. Для v4 берём форматированный
текст и таймкоды слов из головы e2e. Старые установки v3 используют
локальный Silero VAD, через vad_backend либо через совместимый адаптер.

Артефакты пишутся в формате, совместимом со скиллом meeting-transcribe:
    <stem>.transcript.json / .transcript.md / .transcript.srt
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import shutil
import subprocess
import sys
import time
import types
from pathlib import Path


def fmt_ts(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def fmt_ts_srt(seconds: float) -> str:
    # Через целые миллисекунды: округление 59.9996 → 60.0 не даст «00:00:60,000»
    total_ms = max(0, int(round(seconds * 1000)))
    h, rem = divmod(total_ms, 3_600_000)
    m, rem = divmod(rem, 60_000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def native_silero_supported() -> bool:
    """Есть ли в установке v3 свой Silero-бэкенд для vad_backend="silero"."""
    import importlib.util

    try:
        return importlib.util.find_spec("gigaam.silero_vad_utils") is not None
    except ModuleNotFoundError:
        return False


def probe_duration(path: Path) -> float:
    """Полная длительность записи через ffprobe, иначе ValueError."""
    ffprobe = shutil.which("ffprobe")
    if ffprobe is None:
        raise ValueError("ffprobe не найден в PATH")
    try:
        proc = subprocess.run(
            [ffprobe, "-v", "error", "-show_entries", "format=duration",
             "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
            capture_output=True, text=True, timeout=30,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError(f"не удалось выполнить ffprobe: {exc}") from exc
    try:
        duration = float(proc.stdout.strip())
    except ValueError as exc:
        raise ValueError(f"ffprobe не определил длительность: {proc.stderr.strip()}") from exc
    if proc.returncode != 0 or not math.isfinite(duration) or duration < 0:
        raise ValueError(f"ffprobe не определил длительность: {proc.stderr.strip()}")
    return duration


def install_silero_vad_shim() -> None:
    """Регистрирует поддельный gigaam.vad_utils с Silero вместо pyannote."""
    import torch

    import gigaam
    from gigaam.preprocess import load_audio

    try:
        from silero_vad import get_speech_timestamps, load_silero_vad
    except ImportError:
        print(
            "ERROR: не установлен пакет silero-vad (нужен для нарезки без HF-токена).\n"
            "  pip install silero-vad   # в тот же venv, где стоит gigaam\n"
            "  подробнее: references/setup.md → «GigaAM»",
            file=sys.stderr,
        )
        sys.exit(2)

    def segment_audio_file(
        wav_file,
        sr,
        max_duration: float = 22.0,
        min_duration: float = 15.0,
        strict_limit_duration: float = 30.0,
        new_chunk_threshold: float = 0.2,
        device=torch.device("cpu"),
    ):
        audio = load_audio(wav_file)
        print(f"[vad] аудио загружено: {audio.shape[0] / sr:.1f} сек", flush=True)

        vad = load_silero_vad()
        spans = get_speech_timestamps(
            audio, vad, sampling_rate=int(sr), return_seconds=True
        )
        print(f"[vad] speech-сегментов: {len(spans)}", flush=True)

        segments: list = []
        boundaries: list = []
        curr_duration = 0.0
        curr_start = 0.0
        curr_end = 0.0

        def _update(curr_start: float, curr_end: float, curr_duration: float) -> None:
            # Куски длиннее strict_limit_duration режем равномерно — энкодер
            # GigaAM обучен на ≤25 сек, на длинном контексте деградирует.
            if curr_duration > strict_limit_duration:
                n = int(curr_duration / strict_limit_duration) + 1
                step = curr_duration / n
                curr_end = curr_start + step
                for _ in range(n - 1):
                    segments.append(audio[int(curr_start * sr) : int(curr_end * sr)])
                    boundaries.append((curr_start, curr_end))
                    curr_start = curr_end
                    curr_end += step
            segments.append(audio[int(curr_start * sr) : int(curr_end * sr)])
            boundaries.append((curr_start, curr_end))

        total = audio.shape[0] / sr
        for span in spans:
            start = max(0.0, float(span["start"]))
            end = min(total, float(span["end"]))
            if curr_duration == 0.0:
                curr_start = start
            elif curr_duration > new_chunk_threshold and (
                curr_duration + (end - curr_end) > max_duration
                or curr_duration > min_duration
            ):
                _update(curr_start, curr_end, curr_duration)
                curr_start = start
            curr_end = end
            curr_duration = curr_end - curr_start

        if curr_duration > new_chunk_threshold:
            _update(curr_start, curr_end, curr_duration)

        print(f"[vad] чанков для ASR: {len(segments)}", flush=True)
        return segments, boundaries

    mod = types.ModuleType("gigaam.vad_utils")
    mod.segment_audio_file = segment_audio_file  # type: ignore[attr-defined]
    sys.modules["gigaam.vad_utils"] = mod
    gigaam.vad_utils = mod  # type: ignore[attr-defined]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--model", default="v4_rnnt")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--fp16-encoder", action="store_true", default=False)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--output-dir", type=Path, default=None)
    ap.add_argument("--suffix", default="")
    args = ap.parse_args()

    src = args.input.expanduser().resolve()
    out_dir = (args.output_dir or src.parent).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = src.stem + args.suffix

    import gigaam

    lf_kwargs = {"word_timestamps": True, "fr_batch_size": args.batch_size}
    if hasattr(gigaam, "GigaAMVAD"):
        vad_name = "gigaam-vad"
    elif args.model.startswith("v4_"):
        print(
            "ERROR: для GigaAM v4 нужен пакет gigaam 1.0 с GigaAM VAD. "
            "Установка в ~/.venvs/asr-v4 описана в references/setup.md. "
            "Для старой среды укажи --model v3_e2e_rnnt "
            "(в dual_transcribe.py: --gigaam-model v3_e2e_rnnt).",
            file=sys.stderr,
        )
        return 2
    else:
        vad_name = "silero-vad"
        if native_silero_supported():
            lf_kwargs["vad_backend"] = "silero"
        else:
            install_silero_vad_shim()
    print(f"[vad] {vad_name}", flush=True)

    print(f"[gigaam] загружаю модель {args.model} на {args.device}…", flush=True)
    model = gigaam.load_model(
        args.model, device=args.device, fp16_encoder=args.fp16_encoder
    )

    # В SDK 1.0.0 неизвестные kwargs уходят в VAD. Передаём опцию
    # только версиям, которые явно объявляют её в API распознавания.
    if "return_confidence" in inspect.signature(model.transcribe_longform).parameters:
        lf_kwargs["return_confidence"] = True

    started = time.time()
    result = model.transcribe_longform(str(src), **lf_kwargs)
    elapsed = time.time() - started
    # Релиз v4 декодирует raw и e2e за один проход, включая запись без речи.
    # У модели v3 даже с новым пакетом результат по-прежнему одиночный.
    dual_head = isinstance(result, dict)
    if dual_head:
        result = result["e2e"]

    def _conf(obj) -> float | None:
        """Уверенность декодирования, если её отдаёт установленный gigaam.

        PR salute-developers/GigaAM#86 добавляет Word.confidence и
        Segment.confidence. В официальном пакете 1.0.0 поля отсутствуют.
        """
        value = getattr(obj, "confidence", None)
        return round(value, 4) if isinstance(value, (int, float)) else None

    segments = [
        {
            "start": round(s.start, 3),
            "end": round(s.end, 3),
            "text": s.text.strip(),
            "speaker": None,
            "conf": _conf(s),
            "words": [
                {
                    "start": round(w.start, 3),
                    "end": round(w.end, 3),
                    "word": w.text,
                    "conf": _conf(w),
                }
                for w in (s.words or [])
            ],
        }
        for s in result.segments
        if s.text.strip()
    ]
    has_confidence = any(s["conf"] is not None for s in segments)
    # Конец последней реплики может быть задолго до конца записи.
    try:
        duration = probe_duration(src)
        duration_source = "ffprobe"
    except ValueError as e:
        print(
            f"[warn] полная длительность недоступна ({e}); "
            "считаю по концу последней реплики",
            flush=True,
        )
        duration = max((segment["end"] for segment in segments), default=0.0)
        duration_source = "speech_segments"

    meta = {
        "source_file": src.name,
        "engine": "gigaam",
        "model": args.model,
        "device": args.device,
        "fp16_encoder": args.fp16_encoder,
        "vad": vad_name,
        "language": "und" if dual_head else "ru",
        "duration_source": duration_source,
        "duration_hms": fmt_ts(duration),
        "elapsed_seconds": round(elapsed, 1),
        "elapsed_hms": fmt_ts(elapsed),
        "rtf_actual": round(elapsed / duration, 3) if duration else None,
        "segments_count": len(segments),
        "has_confidence": has_confidence,
    }

    json_path = out_dir / f"{stem}.transcript.json"
    md_path = out_dir / f"{stem}.transcript.md"
    srt_path = out_dir / f"{stem}.transcript.srt"

    json_path.write_text(
        json.dumps(
            {"metadata": {"duration_seconds": round(duration, 3), **meta},
             "segments": segments},
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    lines = [
        f"# Транскрипт: {src.name}",
        "",
        f"- Длительность: {meta['duration_hms']}",
        f"- Модель: {args.model} (движок=gigaam, VAD={vad_name}, device={args.device})",
        "- Язык записи не определялся" if dual_head else "- Язык: ru",
        "",
        "---",
        "",
    ]
    lines += [f"[{fmt_ts(s['start'])}] {s['text']}" for s in segments]
    md_path.write_text("\n".join(lines).strip() + "\n", encoding="utf-8")

    srt = []
    for i, s in enumerate(segments, 1):
        srt += [str(i), f"{fmt_ts_srt(s['start'])} --> {fmt_ts_srt(s['end'])}", s["text"], ""]
    srt_path.write_text("\n".join(srt), encoding="utf-8")

    print(
        f"\n✅ GigaAM готово за {fmt_ts(elapsed)} "
        f"(RTF={meta['rtf_actual']}), сегментов: {len(segments)}"
    )
    for p in (md_path, json_path, srt_path):
        print(f"   {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
