# ViT → TrOCR from scratch (learning build)

A from-scratch implementation of a Vision Transformer encoder + Transformer text
decoder (TrOCR-style, image → text), built to *understand* the architecture end to
end — heading toward a handwritten **Devanagari** OCR model.

## Architecture in one line

`image → PatchEmbedding → ViT encoder → memory → text decoder (cross-attention) → characters`

The whole model is the standard Transformer encoder/decoder with two substitutions:
the input embedding is a **patch projection** (not a word lookup), and the decoder
attends to the image via **cross-attention** (Q from text, K/V from the image memory).

## File layout

```
vit_trocr/
  attention.py    # MultiHeadAttention (self / masked-self / cross) + causal_mask()
  encoder.py      # PatchEmbedding, EncoderBlock, ViTEncoder
  decoder.py      # DecoderBlock, TextDecoder
  model.py        # TrOCR: forward (teacher forcing) + generate (autoregressive)
  tokenizer.py    # CharTokenizer (PAD/BOS/EOS + chars)
  train.py        # ToyOCR dataset + teacher-forcing collate + training loop
```





## Reference configs

- **ViT-Base/16:** dim 768, depth 12, heads 12, mlp 3072, patch 16 (~86M params).
- **TrOCR-base decoder:** d_model 1024, 12 decoder layers, 16 heads.
- **Small/CPU (this repo's default):** dim 192, enc/dec depth 4, heads 6, img 64.

## Roadmap to Devanagari (handwritten)

1. Swap `ToyOCR` for real `(image, text)` line pairs.
2. Replace `CharTokenizer` with a Devanagari-aware vocab — decide **grapheme cluster vs. Unicode code point** (matras/conjuncts are separate code points; this also affects how CER is measured).
3. Initialize encoder + decoder from **pretrained** weights (ViT/DeiT + a Devanagari-capable text model) and fine-tune — a from-scratch ViT is too data-hungry for scarce handwriting data.
4. Evaluate with **CER** (character error rate) via greedy/beam `generate`.
5. Data: IIIT-HW-Dev + synthetic augmentation.
