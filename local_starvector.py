"""Load the complete 1B checkpoint without downloading a second StarCoder model."""
import json
from pathlib import Path
import sys

import torch
from torch import nn
from safetensors.torch import load_file
from transformers import GPT2Tokenizer, GPTBigCodeConfig, GPTBigCodeForCausalLM
from torchvision.transforms import Compose, Resize, InterpolationMode, ToTensor, Normalize

sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream/star-vector"))
from starvector.model.adapters.adapter import Adapter
from starvector.model.image_encoder.clip_model import VisionTransformer, LayerNorm


class LocalStarVector(nn.Module):
    def __init__(self, folder, device):
        super().__init__()
        config = json.loads((folder / "config.json").read_text())
        proc = json.loads((folder / "processor_config.json").read_text())
        self.transform = Compose([Resize(proc["size"], InterpolationMode.BICUBIC),
                                  ToTensor(), Normalize(proc["mean"], proc["std"])])
        self.tokenizer = GPT2Tokenizer.from_pretrained(str(folder), local_files_only=True)
        lm = GPTBigCodeConfig(
            vocab_size=config["vocab_size"], n_positions=config["max_position_embeddings"],
            n_embd=config["hidden_size"], n_layer=config["num_hidden_layers"],
            n_head=config["num_attention_heads"], multi_query=config["multi_query"],
            bos_token_id=self.tokenizer.bos_token_id, eos_token_id=self.tokenizer.eos_token_id,
            pad_token_id=self.tokenizer.pad_token_id)
        with torch.device("meta"):
            self.image_encoder = nn.Module()
            self.image_encoder.visual_encoder = VisionTransformer(224, 14, 1024, 23, 16, False)
            self.image_encoder.ln_vision = LayerNorm(1024)
            self.image_projection = Adapter(1024, 2048, config["adapter_norm"], query_length=257)
            self.svg_transformer = nn.Module()
            self.svg_transformer.transformer = GPTBigCodeForCausalLM(lm)
        index = json.loads((folder / "model.safetensors.index.json").read_text())["weight_map"]
        weights = {}
        for filename in sorted(set(index.values())):
            for key, value in load_file(str(folder / filename)).items():
                weights[key.removeprefix("model.")] = value
        # The checkpoint stores the embedding and tied LM head only once.
        weights["svg_transformer.transformer.lm_head.weight"] = weights[
            "svg_transformer.transformer.transformer.wte.weight"]
        self.load_state_dict(weights, strict=True, assign=True)
        decoder = self.svg_transformer.transformer
        decoder.tie_weights()
        if hasattr(decoder.transformer, "bias") and decoder.transformer.bias.is_meta:
            decoder.transformer.bias = torch.ones(decoder.transformer.bias.shape, dtype=torch.bool).tril()
        self.to(device=device, dtype=torch.float16 if device == "cuda" else torch.float32)
        self.eval()

    @torch.inference_mode()
    def predict(self, image):
        decoder = self.svg_transformer.transformer
        pixels = self.transform(image.convert("RGB")).unsqueeze(0).to(decoder.device, decoder.dtype)
        features = self.image_encoder.ln_vision(self.image_encoder.visual_encoder(pixels))
        prompt = self.tokenizer("<svg", add_special_tokens=False, return_tensors="pt").input_ids.to(decoder.device)
        embeds = torch.cat([self.image_projection(features), decoder.get_input_embeddings()(prompt)], dim=1)
        output = decoder.generate(inputs_embeds=embeds, attention_mask=torch.ones(
            embeds.shape[:2], device=decoder.device, dtype=torch.long), max_length=4000,
            do_sample=True, top_p=0.9, num_beams=2, early_stopping=True, use_cache=True,
            stop_strings=["</svg>"], tokenizer=self.tokenizer)
        return self.tokenizer.decode(torch.cat([prompt[0], output[0]]), skip_special_tokens=True)
