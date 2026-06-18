import os
import math
from dataclasses import dataclass
from pathlib import Path
import time
from contextlib import nullcontext
from typing import Dict, Generator, List, Optional, Tuple, Union

import librosa
import numpy as np
import torch
import perth
import pyloudnorm as ln

from safetensors.torch import load_file
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from .models.t3 import T3
from .models.s3tokenizer import S3_SR
from .models.s3gen import S3GEN_SR, S3Gen, S3GenStreamState
from .models.tokenizers import EnTokenizer
from .models.voice_encoder import VoiceEncoder
from .models.t3.modules.cond_enc import T3Cond
from .models.t3.modules.t3_config import T3Config
from .models.s3gen.const import S3GEN_SIL

REPO_ID = "ResembleAI/chatterbox-turbo"

def punc_norm(text: str) -> str:
    """
        Quick cleanup func for punctuation from LLMs or
        containing chars not seen often in the dataset
    """
    if len(text) == 0:
        return "You need to add some text for me to talk."

    # Capitalise first letter
    if text[0].islower():
        text = text[0].upper() + text[1:]

    # Remove multiple space chars
    text = " ".join(text.split())

    # Replace uncommon/llm punc
    punc_to_replace = [
        ("…", ", "),
        (":", ","),
        ("—", "-"),
        ("–", "-"),
        (" ,", ","),
        ("“", "\""),
        ("”", "\""),
        ("‘", "'"),
        ("’", "'"),
    ]
    for old_char_sequence, new_char in punc_to_replace:
        text = text.replace(old_char_sequence, new_char)

    # Add full stop if no ending punc
    text = text.rstrip(" ")
    sentence_enders = {".", "!", "?", "-", ","}
    if not any(text.endswith(p) for p in sentence_enders):
        text += "."

    return text


@dataclass
class Conditionals:
    """
    Conditionals for T3 and S3Gen
    - T3 conditionals:
        - speaker_emb
        - clap_emb
        - cond_prompt_speech_tokens
        - cond_prompt_speech_emb
        - emotion_adv
    - S3Gen conditionals:
        - prompt_token
        - prompt_token_len
        - prompt_feat
        - prompt_feat_len
        - embedding
    """
    t3: T3Cond
    gen: dict

    def to(self, device):
        self.t3 = self.t3.to(device=device)
        for k, v in self.gen.items():
            if torch.is_tensor(v):
                self.gen[k] = v.to(device=device)
        return self

    def save(self, fpath: Path):
        arg_dict = dict(
            t3=self.t3.__dict__,
            gen=self.gen
        )
        torch.save(arg_dict, fpath)

    @classmethod
    def load(cls, fpath, map_location="cpu"):
        if isinstance(map_location, str):
            map_location = torch.device(map_location)
        kwargs = torch.load(fpath, map_location=map_location, weights_only=True)
        return cls(T3Cond(**kwargs['t3']), kwargs['gen'])


@dataclass
class StreamingMetrics:
    """Metrics for streaming TTS generation"""
    latency_to_first_chunk: Optional[float] = None
    rtf: Optional[float] = None
    total_generation_time: Optional[float] = None
    total_audio_duration: Optional[float] = None
    chunk_count: int = 0


class ChatterboxTurboTTS:
    ENC_COND_LEN = 15 * S3_SR
    DEC_COND_LEN = 10 * S3GEN_SR

    def __init__(
        self,
        t3: T3,
        s3gen: S3Gen,
        ve: VoiceEncoder,
        tokenizer: EnTokenizer,
        device: str,
        conds: Conditionals = None,
    ):
        self.sr = S3GEN_SR  # sample rate of synthesized audio
        self.t3 = t3
        self.s3gen = s3gen
        self.ve = ve
        self.tokenizer = tokenizer
        self.device = device
        self.conds = conds
        self.watermarker = perth.PerthImplicitWatermarker()
        self._silence_tokens = torch.tensor([S3GEN_SIL, S3GEN_SIL, S3GEN_SIL], dtype=torch.long, device=device)

    @classmethod
    def from_local(cls, ckpt_dir, device) -> 'ChatterboxTurboTTS':
        ckpt_dir = Path(ckpt_dir)

        # Always load to CPU first for non-CUDA devices to handle CUDA-saved models
        if device in ["cpu", "mps"]:
            map_location = torch.device('cpu')
        else:
            map_location = None

        ve = VoiceEncoder()
        ve.load_state_dict(
            load_file(ckpt_dir / "ve.safetensors")
        )
        ve.to(device).eval()

        # Turbo specific hp
        hp = T3Config(text_tokens_dict_size=50276)
        hp.llama_config_name = "GPT2_medium"
        hp.speech_tokens_dict_size = 6563
        hp.input_pos_emb = None
        hp.speech_cond_prompt_len = 375
        hp.use_perceiver_resampler = False
        hp.emotion_adv = False

        t3 = T3(hp)
        t3_state = load_file(ckpt_dir / "t3_turbo_v1.safetensors")
        if "model" in t3_state.keys():
            t3_state = t3_state["model"][0]
        t3.load_state_dict(t3_state)
        del t3.tfmr.wte
        t3.to(device).eval()
        t3.tfmr_compiled = torch.compile(t3.tfmr)

        s3gen = S3Gen(meanflow=True)
        weights = load_file(ckpt_dir / "s3gen_meanflow.safetensors")
        s3gen.load_state_dict(
            weights, strict=True
        )
        s3gen.to(device).eval()
        #s3gen.compile()

        tokenizer = AutoTokenizer.from_pretrained(ckpt_dir)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        if len(tokenizer) != 50276:
            pass

        conds = None
        builtin_voice = ckpt_dir / "conds.pt"
        if builtin_voice.exists():
            conds = Conditionals.load(builtin_voice, map_location=map_location).to(device)

        return cls(t3, s3gen, ve, tokenizer, device, conds=conds)

    @classmethod
    def from_pretrained(cls, device) -> 'ChatterboxTurboTTS':
        # Check if MPS is available on macOS
        if device == "mps" and not torch.backends.mps.is_available():
            device = "cpu"

        local_path = snapshot_download(
            repo_id=REPO_ID,
            token=os.getenv("HF_TOKEN") or True,
            # Optional: Filter to download only what you need
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.pt", "*.model"]
        )

        return cls.from_local(local_path, device)

    def norm_loudness(self, wav, sr, target_lufs=-27):
        try:
            meter = ln.Meter(sr)
            loudness = meter.integrated_loudness(wav)
            gain_db = target_lufs - loudness
            gain_linear = 10.0 ** (gain_db / 20.0)
            if math.isfinite(gain_linear) and gain_linear > 0.0:
                wav = wav * gain_linear
        except Exception:
            pass

        return wav

    def prepare_conditionals(self, wav_fpath, exaggeration=0.5, norm_loudness=True):
        ## Load and norm reference wav
        s3gen_ref_wav, _sr = librosa.load(wav_fpath, sr=S3GEN_SR)

        assert len(s3gen_ref_wav) / _sr > 5.0, "Audio prompt must be longer than 5 seconds!"

        if norm_loudness:
            s3gen_ref_wav = self.norm_loudness(s3gen_ref_wav, _sr)

        ref_16k_wav = librosa.resample(s3gen_ref_wav, orig_sr=S3GEN_SR, target_sr=S3_SR)

        s3gen_ref_wav = s3gen_ref_wav[:self.DEC_COND_LEN]
        s3gen_ref_dict = self.s3gen.embed_ref(s3gen_ref_wav, S3GEN_SR, device=self.device)

        # Speech cond prompt tokens
        if plen := self.t3.hp.speech_cond_prompt_len:
            s3_tokzr = self.s3gen.tokenizer
            t3_cond_prompt_tokens, _ = s3_tokzr.forward([ref_16k_wav[:self.ENC_COND_LEN]], max_len=plen)
            t3_cond_prompt_tokens = torch.atleast_2d(t3_cond_prompt_tokens).to(self.device)

        # Voice-encoder speaker embedding
        ve_embed = torch.from_numpy(self.ve.embeds_from_wavs([ref_16k_wav], sample_rate=S3_SR))
        ve_embed = ve_embed.mean(axis=0, keepdim=True).to(self.device)

        t3_cond = T3Cond(
            speaker_emb=ve_embed,
            cond_prompt_speech_tokens=t3_cond_prompt_tokens,
            emotion_adv=exaggeration * torch.ones(1, 1, 1),
        ).to(device=self.device)
        self.conds = Conditionals(t3_cond, s3gen_ref_dict)

    def generate(
        self,
        text,
        repetition_penalty=1.2,
        min_p=0.00,
        top_p=0.95,
        audio_prompt_path=None,
        exaggeration=0.0,
        cfg_weight=0.0,
        temperature=0.8,
        top_k=1000,
        norm_loudness=True,
    ):
        if audio_prompt_path:
            self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration, norm_loudness=norm_loudness)
        else:
            assert self.conds is not None, "Please `prepare_conditionals` first or specify `audio_prompt_path`"

        # Norm and tokenize text
        text = punc_norm(text)
        text_tokens = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        text_tokens = text_tokens.input_ids.to(self.device)

        speech_tokens = self.t3.inference_turbo(
            t3_cond=self.conds.t3,
            text_tokens=text_tokens,
            temperature=temperature,
            top_k=top_k,
            top_p=top_p,
            repetition_penalty=repetition_penalty,
        )

        # Turbo inference excludes special speech tokens; append trailing silence only.
        speech_tokens = torch.cat([speech_tokens, self._silence_tokens], dim=0)

        wav, _ = self.s3gen.inference(
            speech_tokens=speech_tokens,
            ref_dict=self.conds.gen,
            n_cfm_timesteps=2,
        )
        wav = wav.squeeze(0).detach().cpu().numpy()
        watermarked_wav = self.watermarker.apply_watermark(wav, sample_rate=self.sr)
        return torch.from_numpy(watermarked_wav).unsqueeze(0)

    def _synthesize_prefix_chunk(
        self,
        tokens_for_chunk: torch.Tensor,
        token_offset: int,
        hift_cache: dict,
        finalize: bool,
        n_cfm_timesteps: int = 2,
    ):
        speech_tokens = tokens_for_chunk.reshape(-1)
        if speech_tokens.numel() == 0:
            return None, 0.0, False

        output_mels, noise_cache = self.s3gen.flow_inference(
            speech_tokens=speech_tokens,
            noised_mels=hift_cache.get("noise_cache"),
            ref_dict=self.conds.gen,
            n_cfm_timesteps=n_cfm_timesteps,
            finalize=finalize,
        )
        hift_cache["noise_cache"] = noise_cache

        token_mel_ratio = int(getattr(self.s3gen.flow, "token_mel_ratio", 2))
        mel_offset = token_offset * token_mel_ratio
        if output_mels.shape[-1] <= mel_offset:
            return None, 0.0, False

        mel_new = output_mels[:, :, mel_offset:]
        mel_cache = hift_cache.get("mel_cache")
        if mel_cache is not None and mel_cache.numel() > 0:
            mel_cat = torch.cat([mel_cache, mel_new], dim=-1)
        else:
            mel_cat = mel_new

        output_wavs, output_sources = self.s3gen.hift_inference(mel_cat, hift_cache["cache_source"])

        cache_samples = 1200
        hift_cache["cache_source"] = output_sources[:, :, -cache_samples:].contiguous()
        hift_cache["mel_history"] = output_mels.shape[-1]

        speech_offset = int(hift_cache.get("speech_offset", 0))
        if speech_offset < 0:
            speech_offset = 0
        if speech_offset > output_wavs.shape[-1]:
            speech_offset = output_wavs.shape[-1]

        wav = output_wavs.squeeze(0)
        wav_new = wav[speech_offset:]

        if hift_cache.get("speech_offset", 0) == 0:
            trim = len(self.s3gen.trim_fade)
            wav_new[:trim] *= self.s3gen.trim_fade

        total_mel_len = mel_cat.shape[-1]
        if total_mel_len > 0:
            samples_per_frame = output_wavs.shape[-1] / float(total_mel_len)
            next_speech_offset = int(round(mel_new.shape[-1] * samples_per_frame))
        else:
            next_speech_offset = 0

        hift_cache["mel_cache"] = mel_new.detach()
        hift_cache["speech_offset"] = next_speech_offset

        audio_duration = wav_new.shape[-1] / self.sr
        return wav_new.detach().cpu(), audio_duration, True

    def generate_stream(
        self,
        text,
        repetition_penalty=1.2,
        top_p=0.95,
        audio_prompt_path=None,
        exaggeration=0.0,
        cfg_weight=0.0,
        temperature=0.8,
        top_k=1000,
        norm_loudness=True,
        chunk_size=25,
        print_metrics=True,
    ) -> Generator[Tuple[torch.Tensor, StreamingMetrics], None, None]:
        """
        Streaming version of generate that yields audio chunks as they are generated.

        Args:
            text: Input text to synthesize
            repetition_penalty: Repetition penalty applied to token sampling
            top_p: Top-p sampling parameter
            audio_prompt_path: Optional path to reference audio for voice cloning
            exaggeration: Emotion exaggeration factor (ignored for Turbo)
            cfg_weight: Classifier-free guidance weight (ignored for Turbo)
            temperature: Sampling temperature
            top_k: Top-k sampling parameter
            norm_loudness: Normalize reference loudness
            chunk_size: Number of speech tokens per chunk
            print_metrics: Whether to print RTF and latency metrics

        Yields:
            Tuple of (audio_chunk, metrics) where audio_chunk is a torch.Tensor
            and metrics contains timing information
        """
        start_time = time.time()
        metrics = StreamingMetrics()

        if audio_prompt_path:
            self.prepare_conditionals(audio_prompt_path, exaggeration=exaggeration, norm_loudness=norm_loudness)
        else:
            assert self.conds is not None, "Please `prepare_conditionals` first or specify `audio_prompt_path`"

        text = punc_norm(text)
        text_tokens = self.tokenizer(text, return_tensors="pt", padding=True, truncation=True)
        text_tokens = text_tokens.input_ids.to(self.device)

        t3_param = next(self.t3.parameters(), None)
        if t3_param is not None:
            self.conds.t3.to(device=self.device, dtype=t3_param.dtype)

        token_hop_len = int(chunk_size)
        token_max_hop_len = int(8 * token_hop_len)
        stream_scale_factor = 4
        pre_lookahead_len = int(getattr(self.s3gen.flow, "pre_lookahead_len", 0))

        token_offset = 0
        hift_cache = {
            "cache_source": torch.zeros(1, 1, 0).to(device=self.device, dtype=self.s3gen.dtype),
            "noise_cache": None,
            "mel_history": 0,
            "mel_cache": None,
            "speech_offset": 0,
        }

        total_audio_length = 0.0
        t3_emit_chunk_size = 1

        token_buffer_capacity = max(1024, (chunk_size * 16) + pre_lookahead_len + 64)
        token_buffer = torch.empty(token_buffer_capacity, dtype=torch.long, device=self.device)
        token_count = 0

        autocast_ctx = (
            torch.autocast(device_type="cuda", dtype=torch.float16)
            if str(self.device).startswith("cuda")
            else nullcontext()
        )

        with torch.inference_mode(), autocast_ctx:

            def _append_tokens(new_tokens: torch.Tensor):
                nonlocal token_buffer, token_count
                flat_tokens = torch.atleast_1d(new_tokens).reshape(-1).to(device=self.device, dtype=torch.long)
                num_new = int(flat_tokens.numel())
                if num_new == 0:
                    return

                required = token_count + num_new
                if required > token_buffer.numel():
                    new_capacity = max(required, token_buffer.numel() * 2)
                    grown = torch.empty(new_capacity, dtype=torch.long, device=self.device)
                    if token_count > 0:
                        grown[:token_count] = token_buffer[:token_count]
                    token_buffer = grown

                token_buffer[token_count:required] = flat_tokens
                token_count = required

            def _maybe_synthesize_ready_chunks():
                nonlocal token_offset, token_hop_len, total_audio_length
                while True:
                    this_hop = token_hop_len
                    required_prefix_len = token_offset + this_hop + pre_lookahead_len
                    if token_count < required_prefix_len:
                        return

                    tokens_for_chunk = token_buffer[:required_prefix_len]

                    audio_tensor, audio_duration, success = self._synthesize_prefix_chunk(
                        tokens_for_chunk=tokens_for_chunk,
                        token_offset=token_offset,
                        hift_cache=hift_cache,
                        finalize=False,
                        n_cfm_timesteps=2,
                    )

                    if success:
                        if metrics.chunk_count == 0:
                            metrics.latency_to_first_chunk = time.time() - start_time
                        metrics.chunk_count += 1
                        total_audio_length += audio_duration
                        yield audio_tensor, metrics

                    token_offset += this_hop
                    token_hop_len = min(token_max_hop_len, token_hop_len * stream_scale_factor)

            for token_chunk in self.t3.inference_turbo_stream(
                t3_cond=self.conds.t3,
                text_tokens=text_tokens,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                chunk_size=t3_emit_chunk_size,
            ):
                _append_tokens(token_chunk)
                yield from _maybe_synthesize_ready_chunks()

            if token_count > token_offset:
                final_tokens = token_buffer[:token_count]

                audio_tensor, audio_duration, success = self._synthesize_prefix_chunk(
                    tokens_for_chunk=final_tokens,
                    token_offset=token_offset,
                    hift_cache=hift_cache,
                    finalize=True,
                    n_cfm_timesteps=2,
                )

                if success:
                    if metrics.chunk_count == 0:
                        metrics.latency_to_first_chunk = time.time() - start_time
                    metrics.chunk_count += 1
                    total_audio_length += audio_duration
                    yield audio_tensor, metrics

        token_offset = 0
        hift_cache.clear()

        metrics.total_generation_time = time.time() - start_time
        metrics.total_audio_duration = total_audio_length
        if total_audio_length > 0:
            metrics.rtf = metrics.total_generation_time / total_audio_length
            if print_metrics:
                print(f"Time to First Audio Chunk: {metrics.latency_to_first_chunk:.3f}s")
                print(f"Total generation time: {metrics.total_generation_time:.3f}s")
                print(f"Total audio duration: {metrics.total_audio_duration:.3f}s")
                print(f"RTF (Real-Time Factor): {metrics.rtf:.3f}")
