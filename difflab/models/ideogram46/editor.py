"""Ideogram 4.6 dev: its fp8 transformer requantized to int8 ConvRot, a Comfy Qwen3-VL 8B, sampled here.

The sampler is `Ideogram46Pipeline` from diffusers 7db8167 for one prompt, ported rather than imported: that tree
changed H3's scheduler and VAE, and its pipeline wants transformers 5.18. Its text features are read with hooks on
the decoder layers, which is the pre-norm output the model was trained on, on any transformers version.

The checkpoint stores every linear as fp8 with a per-row scale; Ampere has no fp8 GEMM, so the blocks are rotated
and requantized as LTX's fp8 files are, 158-163 s on the CPU (2026-12-11), once: the int8 result is kept in
`CONVERTED_DIR` and read back like any Comfy int8 file. On the 3090 a 2 MP picture from words denoises its 12 steps
in 18.5 s, an edit of one in 25 s.

Its text encoder is stock Qwen3-VL-8B-Instruct: against Comfy's int8 repack every norm is bit-identical and every
matrix differs by 2.8%, fp8's own rounding (2026-12-10), so any Comfy int8 Qwen3-VL 8B stands in for it and its
8.8 GB are never fetched. Only the language model runs: the encoder reads text alone, and the pictures go in as VAE
latents.
"""

import gc
import hashlib
import math
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import torch
from accelerate import init_empty_weights
from diffusers import AutoencoderKLFlux2, FlowMatchEulerDiscreteScheduler
from diffusers.image_processor import VaeImageProcessor
from diffusers.utils.torch_utils import randn_tensor
from PIL import Image
from safetensors import SafetensorError, safe_open
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import PreTrainedTokenizerBase, Qwen2Tokenizer, Qwen3VLModel

from difflab import config
from difflab.core import ui
from difflab.core.hub import Checkpoint, ModelFile
from difflab.models import offload
from difflab.models.convrot import GROUP, quantize
from difflab.models.ideogram46.snapback import snapback as snap_back
from difflab.models.ideogram46.transformer import (
    IMAGE_POSITION_OFFSET,
    INPUT_IMAGE_LATENT_INDICATOR,
    LLM_TOKEN_INDICATOR,
    OUTPUT_IMAGE_INDICATOR,
    Ideogram46AttnProcessor,
    Ideogram46Transformer2DModel,
)
from difflab.models.minimax_h3.weights import QuantSpec, swap_quantized_linears
from difflab.models.qwen_image21 import load_text_encoder

OFFICIAL = Checkpoint(
    "ideogram-ai/Ideogram-4.6-dev-fp8",
    "ba43c51b4e8d93cf5f191205be0aa7b4a4dd4e72",
    ("scheduler/*", "tokenizer/*", "vae/*", "transformer/config.json", "text_encoder/config.json"),
)
# The pipeline's own constants at 7db8167: its patching, its reference caps, the decoder layers it reads, and the
# V4_6_TURBO_12 schedule (mu, std, alpha; logSNR clamp).
PATCH = 2
REFERENCE_PATCH = 4
VAE_SCALE = 8
REFERENCE_GRID = VAE_SCALE * REFERENCE_PATCH
MAX_REFERENCE_TOKENS = 20480
MAX_TEXT_TOKENS = 2048
TEXT_LAYERS = (0, 3, 6, 9, 12, 15, 18, 21, 24, 27, 30, 33, 35)
MU, STD, ALPHA = 1.25, 2.25, 0.25
LOGSNR = (-15.0, 18.0)
# t_embedding, adaln_proj and final_layer are what diffusers keeps out of layerwise casting; input_proj's 128
# inputs are below ConvRot's group. They stay bf16, 0.1 GB of the 9.3.
_INT8_OUTSIDE_BLOCKS = ("llm_cond_proj", "ref_latent_proj")
_RENAMES = ((".attention.o", ".attention.to_out.0"),)
# Part of the converted file's name: change it with anything `_convert` decides (which layers go int8, their
# names, the rotation), or a stale file loads in place of the new conversion.
_CONVERSION = f"convrot-{GROUP}-v1"


class _UnmaskedAttnProcessor(Ideogram46AttnProcessor):
    """Every call here is one prompt with no padding, so the segment mask is all true, and PyTorch's SDPA takes
    its flash kernel only without one."""

    def __call__(self, attn: Any, hidden_states: torch.Tensor, attention_mask: Any, image_rotary_emb: Any) -> Any:
        return super().__call__(attn, hidden_states, cast(torch.Tensor, None), image_rotary_emb)


@dataclass
class _Condition:
    """One prompt's packed `[text][reference latents][image]` sequence, the image part left to the sampler."""

    text: torch.Tensor
    references: torch.Tensor | None
    position_ids: torch.Tensor
    segment_ids: torch.Tensor
    indicator: torch.Tensor
    length: int  # text and references: where the image tokens start


def _int8(layer: str) -> bool:
    return layer.startswith("layers.") or layer in _INT8_OUTSIDE_BLOCKS


def _rename(layer: str) -> str:
    for source, target in _RENAMES:
        if layer.endswith(source):
            return layer[: -len(source)] + target
    return layer


def load_transformer(files: Sequence[Path], folder: Path) -> Ideogram46Transformer2DModel:
    saved = _converted(files)
    label = (
        "Loading Ideogram 4.6 transformer (int8)" if saved.exists() else "Converting Ideogram 4.6 transformer to int8"
    )
    with ui.step(label) as detail:
        if saved.exists():
            dense, quant = _split(load_file(saved))
        else:
            dense, quant = _convert(files)
            _keep(saved, dense, quant)
        for layer, spec in quant.items():
            spec.bias = dense.pop(f"{layer}.bias", None)
        with init_empty_weights():
            model = Ideogram46Transformer2DModel.from_config(Ideogram46Transformer2DModel.load_config(folder))
        swap_quantized_linears(model, quant)
        missing, unexpected = model.load_state_dict(dense, strict=False, assign=True)
        if missing or unexpected:
            raise RuntimeError(f"transformer: missing={sorted(missing)[:8]} unexpected={sorted(unexpected)[:8]}")
        for block in model.layers:
            block.attention.set_processor(_UnmaskedAttnProcessor())
        detail(f"{len(quant)} int8 layers")
    frozen: Ideogram46Transformer2DModel = model.requires_grad_(False).eval()
    return frozen


def _converted(files: Sequence[Path]) -> Path:
    """Where `files` are kept as int8: named for the hub blobs they resolve to (each named for its sha256), or a
    local file's path, size and mtime."""
    identity = [f"{path.resolve()}:{path.stat().st_size}:{path.stat().st_mtime_ns}" for path in files]
    digest = hashlib.sha256("\n".join([_CONVERSION, *sorted(identity)]).encode()).hexdigest()[:16]
    return config.CONVERTED_DIR / f"ideogram46-{digest}.safetensors"


def _convert(files: Sequence[Path]) -> tuple[dict[str, torch.Tensor], dict[str, QuantSpec]]:
    with ExitStack() as stack:
        handles = [stack.enter_context(safe_open(str(file), framework="pt", device="cpu")) for file in files]
        where = {key: handle for handle in handles for key in handle.keys()}  # noqa: SIM118 - not a mapping
        scaled = {key.removesuffix(".weight_scale") for key in where if key.endswith(".weight_scale")}
        dense: dict[str, torch.Tensor] = {}
        quant: dict[str, QuantSpec] = {}
        for key, handle in where.items():
            layer, _, leaf = key.rpartition(".")
            if leaf == "weight_scale":
                continue
            tensor = handle.get_tensor(key)
            fp8 = leaf == "weight" and layer in scaled
            if fp8:
                scale = where[f"{layer}.weight_scale"].get_tensor(f"{layer}.weight_scale")
                tensor = tensor.float() * scale.float().reshape(-1, 1)
            if leaf != "weight" or tensor.dim() != 2 or not _int8(layer) or tensor.shape[1] % GROUP:
                dense[f"{_rename(layer)}.{leaf}"] = tensor.to(torch.bfloat16) if fp8 else tensor
            elif layer.endswith(".attention.qkv"):
                block = layer.removesuffix(".qkv")
                for name, part in zip(("to_q", "to_k", "to_v"), tensor.chunk(3), strict=True):
                    quant[f"{block}.{name}"] = QuantSpec(*quantize(part), {})
            else:
                quant[_rename(layer)] = QuantSpec(*quantize(tensor), {})
    return dense, quant


def _keep(path: Path, dense: dict[str, torch.Tensor], quant: dict[str, QuantSpec]) -> None:
    """A failed write costs the next load another conversion, never this one its picture."""
    tensors = dict(dense)
    for layer, spec in quant.items():
        tensors[f"{layer}.weight"], tensors[f"{layer}.weight_scale"] = spec.weight, spec.scale
    try:  # safetensors writes a temporary file beside `path` and renames it, so a half-written file never loads
        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path))
    except (OSError, SafetensorError) as error:  # its writer's I/O errors are the latter
        ui.note(f"the int8 transformer was not kept, so the next load converts it again: {error}")


def _split(tensors: dict[str, torch.Tensor]) -> tuple[dict[str, torch.Tensor], dict[str, QuantSpec]]:
    layers = [key.removesuffix(".weight_scale") for key in tensors if key.endswith(".weight_scale")]
    quant = {
        layer: QuantSpec(tensors.pop(f"{layer}.weight"), tensors.pop(f"{layer}.weight_scale"), {}) for layer in layers
    }
    return tensors, quant


def load_language_model(path: str, folder: Path) -> Qwen3VLModel:
    """The Qwen3-VL the features are read from, without the vision tower it never feeds."""
    inner = cast(Qwen3VLModel, load_text_encoder(path, folder).model)
    inner.visual = None
    return inner


def snapped(size: tuple[int, int], area: float | None = None) -> tuple[int, int]:
    """`size`, scaled to `area` if given, on the reference grid."""
    scale = math.sqrt(area / (size[0] * size[1])) if area else 1.0
    width, height = (max(REFERENCE_GRID, round(side * scale / REFERENCE_GRID) * REFERENCE_GRID) for side in size)
    return width, height


def _shared(pictures: Sequence[Image.Image], count: int) -> list[Image.Image]:
    """Each picture at an equal share of `EDIT46_REFERENCE_MEGAPIXELS`, or its own area if smaller."""
    share = config.EDIT46_REFERENCE_MEGAPIXELS * 1e6 / max(count, 1)
    return [
        picture.resize(snapped(picture.size, min(share, picture.width * picture.height)), Image.Resampling.LANCZOS)
        for picture in pictures
    ]


def _shards(reference: ModelFile | Checkpoint) -> list[Path]:
    if isinstance(reference, Checkpoint):
        folder = reference.fetch()
        found = sorted({path for pattern in reference.files for path in folder.glob(pattern)})
        if not found:
            raise FileNotFoundError(f"{reference} matches no file")
        return found
    return [reference.fetch()]


def _sigmas(steps: int, width: int, height: int) -> list[float]:
    """The logit-normal schedule, its mean shifted by the canvas's area against 512x512."""
    mu = MU + ALPHA * math.log(width * height / (512 * 512))
    z = torch.special.ndtri(torch.linspace(0.0, 1.0, steps + 1, dtype=torch.float64))
    t = 1.0 - torch.special.expit(mu + STD * z)
    t = t.clamp(1.0 / (1.0 + math.exp(0.5 * LOGSNR[1])), 1.0 / (1.0 + math.exp(0.5 * LOGSNR[0])))
    sigmas: list[float] = (1.0 - t).flip(0)[:-1].to(torch.float32).tolist()
    return sigmas


def _reference_positions(grids: Sequence[tuple[int, int]], start: int) -> torch.Tensor:
    """Qwen-VL's mRoPE over `[vision_start, image tokens]` per reference, the first landing on `start`."""
    blocks, following = [], 0
    for grid_h, grid_w in grids:
        offset = following + 1
        h = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        blocks.append(torch.stack([torch.zeros_like(h), h, w], dim=1) + offset)
        following = offset + max(grid_h, grid_w)
    positions = torch.cat(blocks, dim=0)
    return positions - int(positions.min()) + start


class Editor46:
    """Ideogram 4.6 dev, one transformer and one text encoder."""

    def __init__(
        self,
        weights: ModelFile | Checkpoint,
        text_encoder: ModelFile,
        device: str = config.DEVICE,
    ) -> None:
        self.weights = weights
        self.text_encoder = text_encoder
        self.device = torch.device(device)
        self._parts: (
            tuple[Ideogram46Transformer2DModel, Qwen3VLModel, PreTrainedTokenizerBase, AutoencoderKLFlux2] | None
        )
        self._parts = None
        self._pixels = VaeImageProcessor(vae_scale_factor=VAE_SCALE * PATCH)

    def edit(
        self,
        image: Image.Image,
        prompt: str,
        steps: int,
        cfg: float,
        seed: int,
        negative_prompt: str = "",
        donors: Sequence[Image.Image] = (),
        snapback: bool = True,
    ) -> Image.Image:
        """`image` on the reference grid is the output's size and the first reference; `donors` share the rest."""
        size = snapped(image.size)
        start = image if size == image.size else image.resize(size, Image.Resampling.LANCZOS)
        drawn = self._draw([start, *_shared(donors, len(donors))], prompt, size, steps, cfg, seed, negative_prompt)
        return snap_back(drawn, start) if snapback else drawn

    def create(
        self,
        prompt: str,
        size: tuple[int, int],
        steps: int,
        cfg: float,
        seed: int,
        negative_prompt: str = "",
        references: Sequence[Image.Image] = (),
    ) -> Image.Image:
        """A picture on a fresh canvas of `size`, on the /32 grid."""
        return self._draw(_shared(references, len(references)), prompt, size, steps, cfg, seed, negative_prompt)

    def _draw(
        self,
        references: list[Image.Image],
        prompt: str,
        size: tuple[int, int],
        steps: int,
        cfg: float,
        seed: int,
        negative_prompt: str,
    ) -> Image.Image:
        if len(references) > config.EDIT46_MAX_PICTURES:
            raise ValueError(f"Ideogram 4.6 reads at most {config.EDIT46_MAX_PICTURES} pictures, got {len(references)}")
        transformer, _, _, vae = self._loaded()
        width, height = size
        grid_h, grid_w = height // (VAE_SCALE * PATCH), width // (VAE_SCALE * PATCH)
        blocks = transformer.layers

        def run() -> torch.Tensor:
            with ui.EditProgress(transformer, steps) as progress:
                return self._sample(references, prompt, negative_prompt, cfg, steps, seed, grid_h, grid_w, progress)

        settled = offload.fit(blocks, config.EDIT46_RESERVE_BYTES)
        held = torch.cuda.memory_allocated() / 1024**3
        ui.line(f"{settled}/{len(blocks)} transformer blocks resident, {held:.1f} GB held")
        torch.cuda.reset_peak_memory_stats()
        latents: torch.Tensor | None
        try:
            latents = run()
        except torch.OutOfMemoryError:
            # Retried outside the handler, so its traceback lets go of the first attempt's activations.
            if not offload.release():
                raise
            latents = None
        if latents is None:
            ui.note("out of memory with transformer blocks resident: drawing again with every block streaming")
            torch.cuda.reset_peak_memory_stats()
            latents = run()
        offload.release()
        torch.cuda.empty_cache()
        drawn = self._decode(vae, latents, grid_h, grid_w)
        ui.line(f"peak {torch.cuda.max_memory_allocated() / 1024**3:.1f} GB")
        return drawn

    def _sample(
        self,
        references: list[Image.Image],
        prompt: str,
        negative_prompt: str,
        cfg: float,
        steps: int,
        seed: int,
        grid_h: int,
        grid_w: int,
        progress: ui.EditProgress,
    ) -> torch.Tensor:
        transformer, _, _, _ = self._loaded()
        positive = self._condition(prompt, references, grid_h, grid_w)
        negative = self._condition(negative_prompt, [], grid_h, grid_w) if cfg > 1 else None
        scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(OFFICIAL.path / "scheduler")
        scheduler.set_timesteps(
            sigmas=_sigmas(steps, grid_w * VAE_SCALE * PATCH, grid_h * VAE_SCALE * PATCH), device=self.device
        )
        channels = transformer.config.in_channels
        latents = randn_tensor(
            (1, grid_h * grid_w, channels),
            generator=torch.Generator("cpu").manual_seed(seed),
            device=self.device,
            dtype=torch.float32,
        )
        train_steps = scheduler.config.num_train_timesteps

        def velocity(condition: _Condition, latents: torch.Tensor, timestep: torch.Tensor) -> torch.Tensor:
            padding = latents.new_zeros(1, condition.length, channels)
            out: torch.Tensor = transformer(
                hidden_states=torch.cat([padding, latents], dim=1).to(transformer.dtype),
                timestep=timestep,
                encoder_hidden_states=condition.text,
                reference_hidden_states=condition.references,
                position_ids=condition.position_ids,
                segment_ids=condition.segment_ids,
                indicator=condition.indicator,
                return_dict=False,
            )[0]
            return out[:, condition.length :].to(torch.float32)

        for index, t in enumerate(scheduler.timesteps):
            timestep = (1.0 - t.float() / train_steps).expand(1).to(transformer.dtype)
            v = velocity(positive, latents, timestep)
            if negative is not None:
                v_negative = velocity(negative, latents, timestep)
                v = v_negative + cfg * (v - v_negative)
            latents = scheduler.step(-v, t, latents, return_dict=False)[0]
            progress.on_step_end(None, index, t, {})
        return cast(torch.Tensor, latents)

    def _condition(self, prompt: str, references: list[Image.Image], grid_h: int, grid_w: int) -> _Condition:
        transformer, encoder, tokenizer, vae = self._loaded()
        encoded = [self._reference(vae, picture) for picture in references]
        reference_tokens = sum(tokens.shape[0] for tokens, _ in encoded)
        if reference_tokens > MAX_REFERENCE_TOKENS:
            raise ValueError(f"the references need {reference_tokens} tokens, more than {MAX_REFERENCE_TOKENS}")
        # A prompt with references continues the user turn into them, so only a text-only one opens the reply.
        text = f"<|im_start|>user\n{prompt}<|im_end|>\n" + ("" if references else "<|im_start|>assistant\n")
        ids = tokenizer(text, return_tensors="pt", add_special_tokens=False)["input_ids"].to(self.device)
        words = int(ids.shape[1])
        if words > MAX_TEXT_TOKENS:
            raise ValueError(f"the prompt is {words} tokens; Ideogram 4.6 reads at most {MAX_TEXT_TOKENS}")
        layers = cast(nn.ModuleList, encoder.language_model.layers)
        taps: dict[int, torch.Tensor] = {}
        hooks = [
            layers[i].register_forward_hook(lambda _m, _a, out, i=i: taps.__setitem__(i, out)) for i in TEXT_LAYERS
        ]
        try:
            with torch.no_grad():
                encoder(
                    input_ids=ids,
                    attention_mask=torch.ones_like(ids),
                    position_ids=torch.arange(words, device=self.device)[None],
                )
        finally:
            for hook in hooks:
                hook.remove()
        features = torch.stack([taps[i] for i in TEXT_LAYERS], dim=0).permute(1, 2, 3, 0).reshape(1, words, -1)

        length = words + reference_tokens
        total = length + grid_h * grid_w
        position_ids = torch.zeros(1, total, 3, dtype=torch.long)
        indicator = torch.full((1, total), OUTPUT_IMAGE_INDICATOR, dtype=torch.long)
        position_ids[0, :words] = torch.arange(words).unsqueeze(1).expand(words, 3)
        indicator[0, :words] = LLM_TOKEN_INDICATOR
        h = torch.arange(grid_h).view(-1, 1).expand(grid_h, grid_w).reshape(-1)
        w = torch.arange(grid_w).view(1, -1).expand(grid_h, grid_w).reshape(-1)
        position_ids[0, length:] = torch.stack([torch.zeros_like(h), h, w], dim=1) + IMAGE_POSITION_OFFSET
        embedded = features.new_zeros(1, total, features.shape[-1])
        embedded[0, :words] = features[0]
        latents = None
        if encoded:
            position_ids[0, words:length] = _reference_positions([grid for _, grid in encoded], start=words)
            indicator[0, words:length] = INPUT_IMAGE_LATENT_INDICATOR
            latents = torch.zeros(1, total, encoded[0][0].shape[1], device=self.device)
            latents[0, words:length] = torch.cat([tokens for tokens, _ in encoded], dim=0)
            latents = latents.to(transformer.dtype)
        return _Condition(
            text=embedded.to(torch.float32).to(transformer.dtype),
            references=latents,
            position_ids=position_ids.to(self.device),
            segment_ids=torch.ones(1, total, dtype=torch.long, device=self.device),
            indicator=indicator.to(self.device),
            length=length,
        )

    def _reference(self, vae: AutoencoderKLFlux2, picture: Image.Image) -> tuple[torch.Tensor, tuple[int, int]]:
        """A picture as packed reference-latent tokens, normalized by the VAE's batch-norm statistics."""
        pixels = self._pixels.preprocess(picture.convert("RGB")).to(device=self.device, dtype=vae.dtype)
        with torch.no_grad():
            z = vae.encode(pixels).latent_dist.mode().to(torch.float32)
        channels = vae.config.latent_channels
        mean, std = self._statistics(vae, z.dtype)
        shift = mean.view(PATCH, PATCH, channels).permute(2, 0, 1)
        scale = std.view(PATCH, PATCH, channels).permute(2, 0, 1)
        _, _, latent_h, latent_w = z.shape
        tiles = (1, latent_h // PATCH, latent_w // PATCH)
        z = (z - shift.repeat(tiles)) / scale.repeat(tiles)
        grid_h, grid_w = latent_h // REFERENCE_PATCH, latent_w // REFERENCE_PATCH
        z = z.view(1, channels, grid_h, REFERENCE_PATCH, grid_w, REFERENCE_PATCH)
        z = z.permute(0, 2, 4, 3, 5, 1).reshape(grid_h * grid_w, channels * REFERENCE_PATCH**2)
        return z, (grid_h, grid_w)

    def _statistics(self, vae: AutoencoderKLFlux2, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        mean = vae.bn.running_mean.to(device=self.device, dtype=dtype)
        std = torch.sqrt(vae.bn.running_var + vae.config.batch_norm_eps).to(device=self.device, dtype=dtype)
        return mean, std

    def _decode(self, vae: AutoencoderKLFlux2, latents: torch.Tensor, grid_h: int, grid_w: int) -> Image.Image:
        mean, std = self._statistics(vae, latents.dtype)
        z = latents * std.view(1, 1, -1) + mean.view(1, 1, -1)
        channels = z.shape[-1] // PATCH**2
        z = z.view(1, grid_h, grid_w, PATCH, PATCH, channels).permute(0, 5, 1, 3, 2, 4).contiguous()
        z = z.view(1, channels, grid_h * PATCH, grid_w * PATCH)
        with torch.no_grad():
            decoded = vae.decode(z.to(vae.dtype), return_dict=False)[0].float()
        image: Image.Image = self._pixels.postprocess(decoded, output_type="pil")[0]
        return image

    def unload(self) -> None:
        self._parts = None
        gc.collect()
        torch.cuda.empty_cache()

    def _loaded(self) -> tuple[Ideogram46Transformer2DModel, Qwen3VLModel, PreTrainedTokenizerBase, AutoencoderKLFlux2]:
        if self._parts is None:
            self._parts = self._build()
        return self._parts

    def _build(self) -> tuple[Ideogram46Transformer2DModel, Qwen3VLModel, PreTrainedTokenizerBase, AutoencoderKLFlux2]:
        official = OFFICIAL.fetch()
        shards, text_file = _shards(self.weights), self.text_encoder.fetch()

        transformer = load_transformer(shards, official / "transformer")
        offload.stream_blocks(transformer.layers, self.device)
        for name, child in transformer.named_children():
            if name != "layers":
                child.to(self.device)
        encoder = load_language_model(str(text_file), official / "text_encoder")
        language_model = cast(nn.Module, encoder.language_model)
        offload.stream_blocks(cast(nn.ModuleList, language_model.layers), self.device)
        for name, child in language_model.named_children():
            if name != "layers":
                child.to(self.device)
        vae = cast(
            AutoencoderKLFlux2,
            AutoencoderKLFlux2.from_pretrained(official / "vae", torch_dtype=torch.bfloat16).to(self.device).eval(),
        )
        tokenizer = Qwen2Tokenizer.from_pretrained(official / "tokenizer", local_files_only=True)
        return transformer, encoder, tokenizer, vae
