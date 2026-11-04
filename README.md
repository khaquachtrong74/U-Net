# U-Net — Segmentation From Scratch

**This repository is currently empty.** It contains only a `.gitignore` and an MIT
`LICENSE`; no code has been pushed yet. The name records an intent, not a finished thing.

The plan: implement U-Net ([Ronneberger et al., 2015](https://arxiv.org/abs/1505.04597))
by hand, without `segmentation_models_pytorch` or a similar library, because the point is
to understand the architecture rather than call it.

## What U-Net is

An encoder–decoder, fully convolutional, built for image segmentation:

```
input ─► encoder (contract) ──┐                ┌──► decoder (expand) ─► mask
                              └── skips ───────┘
```

- **Encoder** halves resolution while doubling channels: builds semantic context, loses
  location.
- **Bottleneck** is the lowest-resolution, highest-channel representation.
- **Decoder** upsamples back to input resolution.
- **Skip connections** concatenate each encoder feature map into the matching decoder
  level. This is the part that carries the idea: the deep path knows *what* is present but
  not *where*; the skips hand the fine spatial detail back. Segmentation needs both, and
  U-Net gets both without a second network.

The paper also trains on very few annotated images by leaning hard on augmentation
(elastic deformations). That is the second lesson from this architecture: in segmentation
the augmentation pipeline often buys more than architecture tweaks.

## Status

- [ ] Down block — conv–BN–ReLU ×2, then max-pool
- [ ] Bottleneck
- [ ] Up block — transposed conv, concat skip, conv–BN–ReLU ×2
- [ ] Loss — combined soft Dice + binary cross-entropy
- [ ] Training loop with checkpointing
- [ ] Correctness check: overfit a single batch before trusting anything else

## Planned layout

```
src/
  unet.py          model definition
  dataset.py       (image, mask) pairs
  train.py         training loop
tests/
  test_shapes.py   output shape == input shape; skip-concat channel arithmetic
```

## License

MIT — see `LICENSE`.
