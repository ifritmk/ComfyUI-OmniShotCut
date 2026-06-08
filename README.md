# ComfyUI-OmniShotCut

ComfyUI node wrapper for OmniShotCut shot boundary detection.

## Install

This custom node already vendors the OmniShotCut source under:

```text
vendor/OmniShotCut
```

Install the extra Python dependencies in your ComfyUI Python environment:

```powershell
pip install -r ComfyUI/custom_nodes/ComfyUI-OmniShotCut/requirements.txt
```

Download the checkpoint from HuggingFace:

```text
https://huggingface.co/uva-cv-lab/OmniShotCut/blob/main/OmniShotCut_ckpt.pth
```

Put it under ComfyUI's model folder:

```text
ComfyUI/models/OmniShotCut/OmniShotCut_ckpt.pth
```

The node registers `models/OmniShotCut` as a ComfyUI model folder and exposes the checkpoint as a dropdown, so it works the same on local machines and cloud deployments.

## Node

`OmniShotCut Analyze Video`

Inputs:

- `video`: connect the output of ComfyUI `Load Video`.
- `checkpoint_name`: checkpoint file selected from `models/OmniShotCut`.
- `mode`: `default` or `clean_shot`.
- `num_context_frames`: context overlap passed to OmniShotCut.
- `use_cache`: reuse loaded checkpoint between runs.

Outputs:

- `result_json`: JSON string with frame ranges, time ranges, labels, fps and video path.
- `shot_count`: number of detected shots.
- `fps`: detected source video FPS.
