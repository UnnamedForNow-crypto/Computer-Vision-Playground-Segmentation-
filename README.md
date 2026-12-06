# Vision Reveal Lab

A small learning project exploring computer vision models through progressive webcam reveals. I discovered this effect as a practical way to understand segmentation, compare approaches and experiment with OpenCV — not as a production system.

![Progressive reveal timeline](assets/reveal.svg)

## Approaches

### YOLO — Instance segmentation
![YOLO visual explanation](assets/yolo.svg)

### SAM / FastSAM — Class-agnostic segmentation
![SAM visual explanation](assets/sam.svg)

### Mask2Former — Panoptic segmentation
![Mask2Former visual explanation](assets/mask2former.svg)

*Illustrations explain the methods; they are not measured model outputs.*

| Model | What it segments | Class names | Relative compute |
|---|---|---|---|
| YOLO26n-seg | Known object instances | Yes | Lower |
| FastSAM-s | Candidate regions | No | Lower |
| SAM 2.1 tiny | Candidate regions | No | Higher |
| Mask2Former Swin-T | Object instances + background regions | Yes | Higher |

Coverage and speed depend on the scene, checkpoint and hardware. No model guarantees perfect segmentation.

## How to run

Linux • Python 3.13 • [uv](https://docs.astral.sh/uv/) • webcam • desktop OpenCV GUI

```bash
make install
make run
```

Choose a model from the interactive menu, or launch it directly:

```bash
make yolo
make fastsam
make sam
make mask2former
```

- **R** — replay the reveal.
- **Q** — quit.
- The first reveal starts after inference; the screen stays black until then.
- The reveal uses a matching webcam snapshot for the first two groups, then resumes displaying live results. Mask2Former reveals the whole live frame at the final stage.
- The models download on first use. Existing Ultralytics checkpoints can also be placed in `models/`.

The default dependency setup uses CPU PyTorch to avoid unnecessary CUDA packages. GPU users can choose the appropriate PyTorch index for their hardware before syncing. Frame rates vary; threading keeps display responsive but does not accelerate inference.

## Structure

```text
vision-reveal-lab/
├── assets/                 # Visual explanations
├── models/                 # Optional local checkpoints
├── src/
│   ├── from_YOLO.py
│   ├── from_FASTSAM.py
│   ├── from_SAM.py
│   ├── from_Mask2Former.py
│   └── reveal.py           # Camera, mask grouping and timing
├── Makefile
├── pyproject.toml
└── README.md
```

## References

[YOLO](https://github.com/ultralytics/ultralytics) · [FastSAM](https://github.com/CASIA-IVA-Lab/FastSAM) · [SAM 2](https://github.com/facebookresearch/sam2) · [Mask2Former](https://github.com/facebookresearch/Mask2Former)
