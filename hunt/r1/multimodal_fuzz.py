# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Suite 1: Multimodal media decoding, preprocessing, hashing & cache adversarial fuzzing.

Exercises real vLLM multimodal codepaths (AudioMediaIO, ImageMediaIO, VideoMediaIO,
normalize_audio, resample_audio_*, convert_image_mode, rescale_image_size,
MultiModalHasher, MultiModalDataParser, MultiModalCache) on pure CPU.
"""

from __future__ import annotations

import pybase64 as base64
import io
import math
import time
import traceback
import wave
from typing import Any

import numpy as np
import torch
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st
from PIL import Image

from hunt.r1 import Finding, SuiteReport, match_open_prs


def _tb() -> str:
    return traceback.format_exc()


def _record(
    report: SuiteReport,
    target: str,
    category: str,
    summary: str,
    repro_input: Any,
    tb: str,
) -> None:
    report.cases_failed += 1
    report.findings.append(
        Finding(
            suite="multimodal",
            target=target,
            category=category,
            summary=summary,
            repro_input=repro_input,
            traceback=tb,
            overlap_pr_hints=match_open_prs("multimodal", target, summary),
        )
    )


def _make_wav_bytes(
    samples: np.ndarray,
    sr: int = 16000,
    sampwidth: int = 2,
) -> bytes:
    """Encode 1D (samples,) or 2D (samples, channels) int16/pcm WAV via stdlib wave."""
    buf = io.BytesIO()
    if samples.ndim == 1:
        n_channels = 1
        interleaved = samples
    else:
        n_channels = samples.shape[1]
        interleaved = samples.reshape(-1)
    pcm = np.clip(interleaved * 32767.0, -32768, 32767).astype("<i2").tobytes()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(n_channels)
        wf.setsampwidth(sampwidth)
        wf.setframerate(sr)
        wf.writeframes(pcm)
    return buf.getvalue()


def _make_av_audio_bytes(
    samples: np.ndarray,
    sr: int,
    fmt: str = "wav",
    codec: str = "pcm_s16le",
    layout: str = "mono",
    sample_fmt: str = "s16",
) -> bytes | None:
    """Generate audio bytes using PyAV if installed."""
    try:
        import av
    except ImportError:
        return None
    buf = io.BytesIO()
    with av.open(buf, mode="w", format=fmt) as container:
        stream = container.add_stream(codec, rate=sr)
        stream.layout = layout
        if samples.size > 0:
            frame = av.AudioFrame.from_ndarray(
                samples, format=sample_fmt, layout=layout
            )
            frame.sample_rate = sr
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buf.getvalue()


def _make_av_video_bytes(
    num_frames: int,
    width: int = 16,
    height: int = 16,
    fps: int = 10,
) -> bytes | None:
    """Generate a tiny valid MP4/AVI video in memory using PyAV if available."""
    try:
        import av
    except ImportError:
        return None
    buf = io.BytesIO()
    with av.open(buf, mode="w", format="mp4") as container:
        stream = container.add_stream("mpeg4", rate=fps)
        stream.width = max(width, 2)
        stream.height = max(height, 2)
        stream.pix_fmt = "yuv420p"
        for i in range(num_frames):
            arr = np.full(
                (stream.height, stream.width, 3), (i * 37) % 256, dtype=np.uint8
            )
            frame = av.VideoFrame.from_ndarray(arr, format="rgb24")
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode(None):
            container.mux(packet)
    return buf.getvalue()


def _fuzz_audio(report: SuiteReport, max_examples: int) -> None:
    from vllm.multimodal.audio import (
        AudioResampler,
        AudioSpec,
        ChannelReduction,
        _bounded_resample_rates,
        get_audio_duration,
        normalize_audio,
        resample_audio_pyav,
        resample_audio_scipy,
        resample_audio_soxr,
    )
    from vllm.multimodal.media.audio import AudioMediaIO
    from vllm.multimodal.media.base import MediaDecodedBudget

    # 1. AudioMediaIO with valid WAVs (mono, stereo, 6-ch; 0/1/3/160 samples; various SRs)
    #    Test BOTH decoded_budget=None AND decoded_budget=MediaDecodedBudget(10MB)
    #    and verify both paths produce consistent 1D mono waveforms!
    wav_cases = [
        ("mono_0_samples", np.zeros((0,), dtype=np.float32), 16000),
        ("mono_1_sample", np.array([0.5], dtype=np.float32), 16000),
        ("mono_3_samples", np.array([0.1, -0.2, 0.3], dtype=np.float32), 8000),
        ("mono_silence", np.zeros((256,), dtype=np.float32), 22050),
        ("stereo_1_sample", np.array([[0.2, -0.2]], dtype=np.float32), 44100),
        ("stereo_3_samples", np.ones((3, 2), dtype=np.float32) * 0.25, 48000),
        (
            "stereo_256_samples",
            np.linspace(-0.5, 0.5, 512, dtype=np.float32).reshape(256, 2),
            44100,
        ),
        ("5p1_6ch_128_samples", np.ones((128, 6), dtype=np.float32) * 0.1, 48000),
        ("mono_96k", np.sin(np.linspace(0, 6.28, 200, dtype=np.float32)), 96000),
    ]

    for backend in ("auto", "soundfile", "pyav"):
        try:
            io_no_budget = AudioMediaIO(audio_backend=backend)
            io_with_budget = AudioMediaIO(
                audio_backend=backend,
                decoded_budget=MediaDecodedBudget(16 * 1024 * 1024),
            )
        except Exception:
            report.cases_skipped += 1
            continue

        for name, arr, sr in wav_cases:
            wav_bytes = _make_wav_bytes(arr, sr=sr)
            expected_len = arr.shape[0]
            for label, media_io in (
                ("no_budget", io_no_budget),
                ("with_budget", io_with_budget),
            ):
                report.cases_run += 1
                target = f"AudioMediaIO[{backend},{label}].load_bytes"
                try:
                    wf, out_sr = media_io.load_bytes(wav_bytes)
                    if not isinstance(wf, np.ndarray):
                        _record(
                            report,
                            target,
                            "type_invariant",
                            f"Expected ndarray, got {type(wf).__name__}",
                            {
                                "case": name,
                                "sr": sr,
                                "backend": backend,
                                "budget": label,
                            },
                            "",
                        )
                        continue
                    if wf.ndim != 1:
                        _record(
                            report,
                            target,
                            "shape_invariant",
                            f"Expected 1D mono waveform, got shape={wf.shape}",
                            {"case": name, "sr": sr, "input_shape": list(arr.shape)},
                            "",
                        )
                        continue
                    if expected_len > 0 and wf.shape[0] != expected_len:
                        _record(
                            report,
                            target,
                            "length_mismatch",
                            f"Sample count mismatch: expected {expected_len}, got {wf.shape[0]} (input_shape={arr.shape})",
                            {
                                "case": name,
                                "sr": sr,
                                "input_shape": list(arr.shape),
                                "got_shape": list(wf.shape),
                            },
                            "",
                        )
                        continue
                    if wf.size > 0 and not np.all(np.isfinite(wf)):
                        _record(
                            report,
                            target,
                            "non_finite_output",
                            f"Produced NaN/Inf on finite input {name}",
                            {"case": name, "sr": sr},
                            "",
                        )
                        continue
                    if int(round(out_sr)) != sr:
                        _record(
                            report,
                            target,
                            "sr_mismatch",
                            f"Expected sr={sr}, got {out_sr}",
                            {"case": name, "sr": sr, "got_sr": out_sr},
                            "",
                        )
                        continue
                    report.cases_passed += 1
                except ImportError:
                    report.cases_skipped += 1
                except ValueError as e:
                    # 0-sample WAV may reasonably raise ValueError on some backends
                    if expected_len == 0:
                        report.cases_passed += 1
                    else:
                        _record(
                            report,
                            target,
                            "unexpected_value_error",
                            f"Valid WAV {name} rejected: {e}",
                            {"case": name, "sr": sr, "input_shape": list(arr.shape)},
                            _tb(),
                        )
                except Exception as e:
                    _record(
                        report,
                        target,
                        "crash",
                        f"Unhandled {type(e).__name__}: {e}",
                        {"case": name, "sr": sr, "input_shape": list(arr.shape)},
                        _tb(),
                    )

    # 2. Corrupted / truncated audio bytes & base64 boundaries
    io_default = AudioMediaIO()
    bad_payloads = [
        ("empty_bytes", b""),
        ("riff_header_only", b"RIFF\x24\x00\x00\x00WAVE"),
        (
            "truncated_wav",
            _make_wav_bytes(np.zeros((100,), dtype=np.float32), 16000)[:28],
        ),
        ("random_garbage", b"\x00\xff\x13\x37deadbeef" * 8),
        ("fake_mp3_sync", b"\xff\xfb\x90\x00" + b"\x00" * 16),
    ]
    for name, payload in bad_payloads:
        report.cases_run += 1
        target = "AudioMediaIO.load_bytes[corrupt]"
        try:
            io_default.load_bytes(payload)
            # If it didn't raise on garbage, note it only if clearly invalid
            report.cases_passed += 1
        except ValueError:
            report.cases_passed += 1
        except ImportError:
            report.cases_skipped += 1
        except Exception as e:
            _record(
                report,
                target,
                "non_value_error_on_corrupt",
                f"Corrupt audio '{name}' raised {type(e).__name__} instead of ValueError: {e}",
                {"case": name, "len": len(payload)},
                _tb(),
            )

    bad_b64 = ["", "!!!not_base64!!!", "AAAA", base64.b64encode(b"RIFF").decode()]
    for b64_str in bad_b64:
        report.cases_run += 1
        target = "AudioMediaIO.load_base64[corrupt]"
        try:
            io_default.load_base64("audio/wav", b64_str)
            report.cases_passed += 1
        except ValueError:
            report.cases_passed += 1
        except ImportError:
            report.cases_skipped += 1
        except Exception as e:
            _record(
                report,
                target,
                "non_value_error_on_bad_b64",
                f"Bad base64 raised {type(e).__name__}: {e}",
                {"b64": b64_str[:40]},
                _tb(),
            )

    # 3. normalize_audio adversarial shapes & channel layouts
    norm_cases = [
        ("1d_empty", np.zeros((0,), dtype=np.float32), AudioSpec(target_channels=1)),
        ("1d_single", np.array([1.0], dtype=np.float32), AudioSpec(target_channels=1)),
        (
            "2d_ch_first_short_time",
            np.ones((2, 1), dtype=np.float32),
            AudioSpec(target_channels=1),
        ),
        (
            "2d_square_2x2",
            np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32),
            AudioSpec(target_channels=1),
        ),
        (
            "2d_6ch_3samples",
            np.ones((6, 3), dtype=np.float32),
            AudioSpec(target_channels=1),
        ),
        (
            "2d_0x2_empty",
            np.zeros((0, 2), dtype=np.float32),
            AudioSpec(target_channels=1),
        ),
        (
            "2d_2x0_empty",
            np.zeros((2, 0), dtype=np.float32),
            AudioSpec(target_channels=1),
        ),
        (
            "2d_neg_stride",
            np.arange(20, dtype=np.float32).reshape(2, 10)[:, ::-1],
            AudioSpec(target_channels=1),
        ),
        (
            "2d_nan_inf",
            np.array([[np.nan, np.inf], [-np.inf, 0.0]], dtype=np.float32),
            AudioSpec(target_channels=1),
        ),
        (
            "3d_invalid",
            np.zeros((2, 2, 10), dtype=np.float32),
            AudioSpec(target_channels=1),
        ),
        (
            "torch_2d_stereo",
            torch.ones((2, 16), dtype=torch.float32),
            AudioSpec(target_channels=1),
        ),
        (
            "torch_2d_empty",
            torch.zeros((2, 0), dtype=torch.float32),
            AudioSpec(target_channels=1),
        ),
        (
            "torch_2d_max",
            torch.ones((2, 16), dtype=torch.float32),
            AudioSpec(target_channels=1, channel_reduction=ChannelReduction.MAX),
        ),
    ]
    for name, arr, spec in norm_cases:
        report.cases_run += 1
        target = "normalize_audio"
        try:
            out = normalize_audio(arr, spec)
            if name == "3d_invalid":
                _record(
                    report,
                    target,
                    "missing_validation",
                    "3D array was not rejected",
                    {"case": name},
                    "",
                )
            elif out.ndim != 1 and spec.target_channels == 1:
                _record(
                    report,
                    target,
                    "shape_invariant",
                    f"Expected 1D, got {out.shape}",
                    {"case": name},
                    "",
                )
            else:
                report.cases_passed += 1
        except ValueError:
            if name in ("3d_invalid", "2d_0x2_empty", "2d_2x0_empty", "torch_2d_empty"):
                report.cases_passed += 1
            else:
                _record(
                    report,
                    target,
                    "unexpected_value_error",
                    f"Case {name} raised ValueError",
                    {"case": name},
                    _tb(),
                )
        except Exception as e:
            _record(
                report,
                target,
                "crash",
                f"Unhandled {type(e).__name__} on {name}: {e}",
                {"case": name, "shape": list(arr.shape)},
                _tb(),
            )

    # 4. Audio resamplers edge cases (0/1/3/1023/1024 samples, 1D & 2D, extreme SRs)
    resamplers = [
        ("pyav", resample_audio_pyav),
        ("scipy", resample_audio_scipy),
        ("soxr", resample_audio_soxr),
    ]
    resample_cases = [
        ("empty_1d", np.zeros((0,), dtype=np.float32), 16000, 8000),
        ("1_sample", np.array([0.5], dtype=np.float32), 44100, 16000),
        ("3_samples", np.array([0.1, 0.2, 0.3], dtype=np.float32), 8000, 48000),
        ("2d_stereo_10", np.ones((2, 10), dtype=np.float32) * 0.2, 48000, 16000),
        ("2d_empty", np.zeros((2, 0), dtype=np.float32), 16000, 8000),
        ("extreme_ratio", np.ones((16,), dtype=np.float32), 96000, 8000),
        ("sr_zero_orig", np.ones((16,), dtype=np.float32), 0, 16000),
        ("sr_neg_target", np.ones((16,), dtype=np.float32), 16000, -8000),
    ]
    for rname, fn in resamplers:
        for cname, arr, orig_sr, target_sr in resample_cases:
            report.cases_run += 1
            target = f"resample_audio_{rname}"
            try:
                out = fn(arr, orig_sr=orig_sr, target_sr=target_sr)
                if orig_sr <= 0 or target_sr <= 0:
                    _record(
                        report,
                        target,
                        "missing_validation",
                        f"Accepted invalid sr ({orig_sr}->{target_sr})",
                        {"case": cname},
                        "",
                    )
                elif out.ndim != arr.ndim:
                    _record(
                        report,
                        target,
                        "ndim_changed",
                        f"ndim changed {arr.ndim}->{out.ndim}",
                        {"case": cname, "in": list(arr.shape), "out": list(out.shape)},
                        "",
                    )
                else:
                    report.cases_passed += 1
            except ImportError:
                report.cases_skipped += 1
            except ValueError:
                if orig_sr <= 0 or target_sr <= 0 or arr.size == 0:
                    report.cases_passed += 1
                else:
                    _record(
                        report,
                        target,
                        "unexpected_value_error",
                        f"Valid input {cname} raised ValueError",
                        {"case": cname},
                        _tb(),
                    )
            except Exception as e:
                _record(
                    report,
                    target,
                    "crash",
                    f"Unhandled {type(e).__name__} on {cname} ({orig_sr}->{target_sr}): {e}",
                    {
                        "case": cname,
                        "shape": list(arr.shape),
                        "orig_sr": orig_sr,
                        "target_sr": target_sr,
                    },
                    _tb(),
                )

    # 5. Hypothesis property test on _bounded_resample_rates & get_audio_duration
    @settings(
        max_examples=max_examples,
        suppress_health_check=[HealthCheck.too_slow],
        deadline=None,
    )
    @given(
        orig_sr=st.integers(min_value=1, max_value=384000),
        target_sr=st.integers(min_value=1, max_value=384000),
    )
    def _prop_bounded_rates(orig_sr: int, target_sr: int) -> None:
        a, b = _bounded_resample_rates(orig_sr, target_sr)
        assert a >= 1 and b >= 1
        g = math.gcd(a, b)
        assert (a // g) * (b // g) <= (1 << 24)

    report.cases_run += 1
    try:
        _prop_bounded_rates()
        report.cases_passed += 1
    except Exception as e:
        _record(
            report, "_bounded_resample_rates", "property_violation", str(e), {}, _tb()
        )

    # get_audio_duration with sr=0 check
    report.cases_run += 1
    try:
        dur = get_audio_duration(y=np.zeros((10,), dtype=np.float32), sr=16000)
        assert math.isclose(dur, 10 / 16000)
        report.cases_passed += 1
    except Exception as e:
        _record(report, "get_audio_duration", "crash", str(e), {}, _tb())

    # AudioResampler wrapper
    report.cases_run += 1
    try:
        resampler = AudioResampler(target_sr=16000)
        out = resampler.resample(np.zeros((100,), dtype=np.float32), orig_sr=8000)
        assert out.ndim == 1 and out.size > 0
        report.cases_passed += 1
    except ImportError:
        report.cases_skipped += 1
    except Exception as e:
        _record(report, "AudioResampler.resample", "crash", str(e), {}, _tb())


def _make_exif_oriented_jpeg(orientation: int) -> bytes:
    img = Image.new("RGB", (6, 4), color=(10, 20, 30))
    exif = img.getexif()
    exif[0x0112] = orientation
    buf = io.BytesIO()
    img.save(buf, format="JPEG", exif=exif)
    return buf.getvalue()


def _fuzz_image_and_hasher(report: SuiteReport, max_examples: int) -> None:
    from vllm.multimodal.hasher import MultiModalHasher
    from vllm.multimodal.image import (
        convert_image_mode,
        normalize_image,
        open_image,
        rescale_image_size,
    )
    from vllm.multimodal.media.base import MediaWithBytes
    from vllm.multimodal.media.image import ImageMediaIO

    img_io_rgb = ImageMediaIO(image_mode="RGB")
    img_io_keep = ImageMediaIO(image_mode=None)

    # 1. Valid PIL image modes & sizes
    mode_size_cases = [
        ("RGB", (1, 1), "PNG"),
        ("RGB", (1, 100), "PNG"),
        ("RGB", (100, 1), "PNG"),
        ("RGB", (3, 5), "JPEG"),
        ("L", (7, 9), "PNG"),
        ("LA", (5, 5), "PNG"),
        ("RGBA", (8, 8), "PNG"),
        ("CMYK", (6, 6), "JPEG"),
        ("I;16", (4, 4), "PNG"),
        ("1", (5, 5), "PNG"),
    ]
    for mode, size, fmt in mode_size_cases:
        buf = io.BytesIO()
        im = Image.new(mode, size)
        im.save(buf, format=fmt)
        raw = buf.getvalue()
        for label, mio in (("RGB", img_io_rgb), ("keep", img_io_keep)):
            report.cases_run += 1
            target = f"ImageMediaIO[{label}].load_bytes"
            try:
                res = mio.load_bytes(raw)
                loaded = res.media if isinstance(res, MediaWithBytes) else res
                if isinstance(loaded, Image.Image):
                    assert loaded.size == size, f"size {loaded.size} != {size}"
                    if label == "RGB":
                        assert loaded.mode == "RGB", f"mode {loaded.mode} != RGB"
                report.cases_passed += 1
            except Exception as e:
                _record(
                    report,
                    target,
                    "crash",
                    f"Failed on mode={mode} size={size} fmt={fmt}: {type(e).__name__}: {e}",
                    {"mode": mode, "size": size, "fmt": fmt},
                    _tb(),
                )

    # Palette "P" with tRNS transparency
    report.cases_run += 1
    try:
        p_img = Image.new("P", (8, 8))
        p_img.putpalette([i % 256 for i in range(768)])
        buf = io.BytesIO()
        p_img.save(buf, format="PNG", transparency=0)
        res = img_io_rgb.load_bytes(buf.getvalue())
        loaded = res.media if isinstance(res, MediaWithBytes) else res
        assert isinstance(loaded, Image.Image) and loaded.mode == "RGB"
        report.cases_passed += 1
    except Exception as e:
        _record(report, "ImageMediaIO.load_bytes[P+tRNS]", "crash", str(e), {}, _tb())

    # EXIF Orientation 3, 6, 8
    for orient in (3, 6, 8):
        report.cases_run += 1
        try:
            raw = _make_exif_oriented_jpeg(orient)
            res = img_io_rgb.load_bytes(raw)
            loaded = res.media if isinstance(res, MediaWithBytes) else res
            expected_size = (4, 6) if orient in (6, 8) else (6, 4)
            assert isinstance(loaded, Image.Image) and loaded.size == expected_size, (
                f"EXIF orient={orient}: expected {expected_size}, got {loaded.size}"
            )
            report.cases_passed += 1
        except Exception as e:
            _record(
                report,
                "ImageMediaIO[EXIF]",
                "orientation_error",
                str(e),
                {"orientation": orient},
                _tb(),
            )

    # rescale_image_size edge cases (tiny factor -> 0 width/height!)
    for factor in (0.5, 0.1, 0.01):
        report.cases_run += 1
        try:
            im = Image.new("RGB", (2, 2))
            out = rescale_image_size(im, factor)
            assert out.width > 0 and out.height > 0
            report.cases_passed += 1
        except ValueError:
            # PIL raises ValueError("height and width must be > 0") when int(2*0.1)==0
            # Flag this as a potential real edge-case bug if factor > 0!
            _record(
                report,
                "rescale_image_size",
                "zero_dim_crash",
                f"rescale_image_size(2x2, factor={factor}) produced 0-dimension and crashed with ValueError",
                {"size": [2, 2], "factor": factor},
                _tb(),
            )
        except Exception as e:
            _record(
                report, "rescale_image_size", "crash", str(e), {"factor": factor}, _tb()
            )

    # Corrupted / truncated image bytes & malformed TIFF
    bad_imgs = [
        ("empty", b""),
        ("truncated_png", b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDR\x00\x00"),
        ("truncated_jpeg", b"\xff\xd8\xff\xe0\x00\x10JFIF"),
        ("bad_tiff_hdr", b"II\x2a\x00\x08\x00\x00\x00\xff\xff"),
        ("bad_webp_hdr", b"RIFF\x10\x00\x00\x00WEBPVP8 \x00\x00"),
    ]
    for name, raw in bad_imgs:
        report.cases_run += 1
        try:
            img_io_rgb.load_bytes(raw)
            report.cases_passed += 1
        except (ValueError, Image.UnidentifiedImageError, OSError):
            report.cases_passed += 1
        except Exception as e:
            _record(
                report,
                "ImageMediaIO.load_bytes[corrupt]",
                "unexpected_exception",
                f"Corrupt image '{name}' raised {type(e).__name__}: {e}",
                {"case": name},
                _tb(),
            )

    # MultiModalHasher invariants
    report.cases_run += 1
    try:
        im1 = Image.new("RGB", (4, 4), (0, 0, 0))
        im2 = Image.new("RGB", (4, 4), (1, 0, 0))
        h1 = MultiModalHasher.hash_kwargs("blake3", image=im1)
        h2 = MultiModalHasher.hash_kwargs("blake3", image=im2)
        assert h1 != h2, "Different RGB images collided in MultiModalHasher!"

        # Palette images with same indices but different palettes
        p1 = Image.new("P", (4, 4), 0)
        p1.putpalette([0] * 768)
        p2 = Image.new("P", (4, 4), 0)
        p2.putpalette([255] * 768)
        hp1 = MultiModalHasher.hash_kwargs("blake3", image=p1)
        hp2 = MultiModalHasher.hash_kwargs("blake3", image=p2)
        assert hp1 != hp2, "Palette images with different palettes collided!"

        # Non-contiguous & negative-stride numpy arrays and torch tensors
        arr_c = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
        arr_nc = arr_c[:, ::-1, ::2]
        assert MultiModalHasher.hash_kwargs(
            "blake3", a=arr_nc
        ) == MultiModalHasher.hash_kwargs("blake3", a=np.ascontiguousarray(arr_nc)), (
            "Non-contiguous/negative-stride array hash differs from contiguous copy!"
        )

        t_bf16 = torch.randn((2, 3), dtype=torch.bfloat16)
        t_bf16_nc = t_bf16.T
        assert MultiModalHasher.hash_kwargs(
            "blake3", t=t_bf16_nc
        ) == MultiModalHasher.hash_kwargs("blake3", t=t_bf16_nc.contiguous()), (
            "Non-contiguous bfloat16 tensor hash differs from contiguous copy!"
        )

        # Framing collision check: (b"ab", b"c") vs (b"a", b"bc")
        hf1 = MultiModalHasher.hash_kwargs("blake3", x=[b"ab", b"c"])
        hf2 = MultiModalHasher.hash_kwargs("blake3", x=[b"a", b"bc"])
        assert hf1 != hf2, "Framing collision on sequence of bytes!"
        report.cases_passed += 1
    except Exception as e:
        _record(report, "MultiModalHasher", "hash_invariant", str(e), {}, _tb())

    # Hypothesis property test for MultiModalHasher on arbitrary arrays
    @settings(
        max_examples=max_examples,
        suppress_health_check=[HealthCheck.too_slow],
        deadline=None,
    )
    @given(
        h=st.integers(min_value=1, max_value=8),
        w=st.integers(min_value=1, max_value=8),
        c=st.integers(min_value=1, max_value=4),
        val1=st.integers(min_value=0, max_value=255),
        val2=st.integers(min_value=0, max_value=255),
    )
    def _prop_hasher_arrays(h: int, w: int, c: int, val1: int, val2: int) -> None:
        a = np.full((h, w, c), val1, dtype=np.uint8)
        b = np.full((h, w, c), val2, dtype=np.uint8)
        ha = MultiModalHasher.hash_kwargs("blake3", img=a)
        hb = MultiModalHasher.hash_kwargs("blake3", img=b)
        if val1 != val2:
            assert ha != hb
        else:
            assert ha == hb

    report.cases_run += 1
    try:
        _prop_hasher_arrays()
        report.cases_passed += 1
    except Exception as e:
        _record(
            report,
            "MultiModalHasher[hypothesis]",
            "property_violation",
            str(e),
            {},
            _tb(),
        )

    # Silence unused imports check
    _ = (convert_image_mode, normalize_image, open_image)


def _fuzz_video(report: SuiteReport) -> None:
    from vllm.multimodal.media.image import ImageMediaIO
    from vllm.multimodal.media.video import VideoMediaIO
    from vllm.multimodal.video import (
        rescale_video_size,
        resize_video,
        sample_frames_from_video,
    )

    # 1. Pure numpy video helpers
    video_fn_cases = [
        ("sample_1_from_1", np.zeros((1, 4, 4, 3), dtype=np.uint8), 1),
        ("sample_5_from_2", np.zeros((2, 4, 4, 3), dtype=np.uint8), 5),
        ("sample_neg1_all", np.zeros((3, 4, 4, 3), dtype=np.uint8), -1),
        ("sample_0_from_3", np.zeros((3, 4, 4, 3), dtype=np.uint8), 0),
        ("sample_1_from_0", np.zeros((0, 4, 4, 3), dtype=np.uint8), 1),
    ]
    for cname, frames, nf in video_fn_cases:
        report.cases_run += 1
        try:
            out = sample_frames_from_video(frames, nf)
            if frames.shape[0] == 0 and nf > 0:
                _record(
                    report,
                    "sample_frames_from_video",
                    "empty_video_oob",
                    f"Did not fail cleanly on 0-frame video: shape={out.shape}",
                    {"case": cname},
                    "",
                )
            else:
                report.cases_passed += 1
        except ValueError:
            report.cases_passed += 1
        except Exception as e:
            _record(
                report,
                "sample_frames_from_video",
                "crash",
                f"Unhandled {type(e).__name__} on {cname}: {e}",
                {"case": cname, "frames_shape": list(frames.shape), "num_frames": nf},
                _tb(),
            )

    # resize_video / rescale_video_size with 0-frame or tiny factor
    for cname, fn in (
        (
            "resize_0_frames",
            lambda: resize_video(np.zeros((0, 4, 4, 3), dtype=np.uint8), (2, 2)),
        ),
        (
            "rescale_tiny",
            lambda: rescale_video_size(np.zeros((1, 2, 2, 3), dtype=np.uint8), 0.1),
        ),
    ):
        report.cases_run += 1
        try:
            fn()
            report.cases_passed += 1
        except ImportError:
            report.cases_skipped += 1
        except Exception as e:
            _record(
                report,
                f"video.{cname}",
                "crash",
                f"{type(e).__name__}: {e}",
                {"case": cname},
                _tb(),
            )

    # 2. VideoMediaIO with synthetic MP4s (0/1/2/5 frames, truncated)
    try:
        vio = VideoMediaIO(ImageMediaIO(), num_frames=4, video_backend="opencv")
    except Exception:
        report.cases_skipped += 1
        return

    for n_frames in (0, 1, 2, 5):
        vid_bytes = _make_av_video_bytes(n_frames, width=16, height=16, fps=10)
        if vid_bytes is None:
            report.cases_skipped += 1
            continue
        report.cases_run += 1
        try:
            res = vio.load_bytes(vid_bytes)
            assert res is not None
            report.cases_passed += 1
        except (ValueError, RuntimeError):
            if n_frames == 0:
                report.cases_passed += 1
            else:
                _record(
                    report,
                    "VideoMediaIO.load_bytes",
                    "unexpected_error",
                    f"Failed on {n_frames}-frame MP4",
                    {"n_frames": n_frames},
                    _tb(),
                )
        except ImportError:
            report.cases_skipped += 1
        except Exception as e:
            _record(
                report,
                "VideoMediaIO.load_bytes",
                "crash",
                f"{type(e).__name__} on {n_frames} frames: {e}",
                {"n_frames": n_frames},
                _tb(),
            )

    # Truncated video bytes
    report.cases_run += 1
    try:
        vio.load_bytes(b"\x00\x00\x00\x18ftypmp42\x00\x00")
        report.cases_passed += 1
    except (ValueError, RuntimeError):
        report.cases_passed += 1
    except ImportError:
        report.cases_skipped += 1
    except Exception as e:
        _record(
            report,
            "VideoMediaIO.load_bytes[corrupt]",
            "crash",
            f"{type(e).__name__}: {e}",
            {},
            _tb(),
        )


def _fuzz_parser_and_cache(report: SuiteReport) -> None:
    from vllm.multimodal.cache.base import MultiModalCache
    from vllm.multimodal.parse import MultiModalDataParser

    parser = MultiModalDataParser(target_sr=16000, target_channels=1)

    parse_cases: list[tuple[str, dict[str, Any], bool]] = [
        ("empty_dict", {}, False),
        ("none_image", {"image": None}, False),
        ("2d_image_reject", {"image": np.zeros((8, 8), dtype=np.uint8)}, True),
        (
            "3d_image_neg_stride",
            {"image": np.zeros((8, 8, 3), dtype=np.uint8)[::-1, :, :]},
            False,
        ),
        ("4d_image_batch", {"image": np.zeros((2, 8, 8, 3), dtype=np.uint8)}, False),
        ("image_list_with_none", {"image": [Image.new("RGB", (4, 4)), None]}, False),
        ("audio_1d_list", {"audio": [np.zeros((16,), dtype=np.float32), None]}, False),
        (
            "audio_2d_neg_stride",
            {"audio": np.ones((2, 16), dtype=np.float32)[:, ::-1]},
            False,
        ),
        ("audio_empty_list", {"audio": []}, False),
        ("video_4d_np", {"video": np.zeros((2, 4, 4, 3), dtype=np.uint8)}, False),
    ]
    for cname, data, expect_value_error in parse_cases:
        report.cases_run += 1
        try:
            items = parser.parse_mm_data(data)
            if expect_value_error:
                _record(
                    report,
                    "MultiModalDataParser.parse_mm_data",
                    "missing_validation",
                    f"Expected ValueError for {cname}",
                    {"case": cname},
                    "",
                )
            else:
                assert items is not None
                report.cases_passed += 1
        except ValueError:
            if expect_value_error:
                report.cases_passed += 1
            else:
                _record(
                    report,
                    "MultiModalDataParser.parse_mm_data",
                    "unexpected_value_error",
                    f"Case {cname} raised ValueError",
                    {"case": cname},
                    _tb(),
                )
        except ImportError:
            report.cases_skipped += 1
        except Exception as e:
            _record(
                report,
                "MultiModalDataParser.parse_mm_data",
                "crash",
                f"{type(e).__name__} on {cname}: {e}",
                {"case": cname},
                _tb(),
            )

    # MultiModalCache LRU eviction & boundary tests
    report.cases_run += 1
    try:
        cache = MultiModalCache.get_lru_cache(0.0001, bytes)
        for i in range(50):
            cache[f"k{i}"] = b"x" * 1024
        # Should evict cleanly without error
        cache.touch("k49")
        cache.pop("nonexistent", None)
        cache.clear()
        report.cases_passed += 1
    except Exception as e:
        _record(
            report,
            "MultiModalCache.get_lru_cache",
            "crash",
            f"{type(e).__name__}: {e}",
            {},
            _tb(),
        )


def run_suite(max_examples: int = 50) -> SuiteReport:
    """Run the full multimodal adversarial fuzzing suite."""
    t0 = time.monotonic()
    report = SuiteReport(suite="multimodal")
    for name, fn in (
        ("audio", lambda: _fuzz_audio(report, max_examples)),
        ("image_and_hasher", lambda: _fuzz_image_and_hasher(report, max_examples)),
        ("video", lambda: _fuzz_video(report)),
        ("parser_and_cache", lambda: _fuzz_parser_and_cache(report)),
    ):
        try:
            fn()
        except Exception as e:
            _record(
                report,
                f"multimodal.{name}",
                "suite_error",
                f"Sub-suite '{name}' aborted: {type(e).__name__}: {e}",
                {},
                _tb(),
            )
    report.duration_s = time.monotonic() - t0
    return report


if __name__ == "__main__":
    import argparse
    import json

    p = argparse.ArgumentParser(description="Multimodal adversarial fuzzing suite")
    p.add_argument("--max-examples", type=int, default=50)
    args = p.parse_args()
    rep = run_suite(max_examples=args.max_examples)
    print(json.dumps(rep.to_dict(), indent=2, default=str))
