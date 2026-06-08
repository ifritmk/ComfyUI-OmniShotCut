# -*- coding: utf-8 -*-
import importlib
import json
import os
import sys
import tempfile
import threading
from contextlib import contextmanager
from pathlib import Path

import folder_paths

NODE_DIR = Path(__file__).resolve().parent
VENDOR_DIR = NODE_DIR / "vendor" / "OmniShotCut"
MODEL_FOLDER_NAME = "omnishotcut"
MODEL_DIR = os.path.join(folder_paths.models_dir, "OmniShotCut")
_MODEL_CACHE = {}
_CACHE_LOCK = threading.Lock()
_OMNI_MODULES = None
_OMNI_LOCK = threading.Lock()
_OMNI_ROOT_MODULES = ("architecture", "config", "datasets", "test_code", "util")

if MODEL_FOLDER_NAME not in folder_paths.folder_names_and_paths:
    folder_paths.folder_names_and_paths[MODEL_FOLDER_NAME] = (
        [MODEL_DIR],
        folder_paths.supported_pt_extensions,
    )
else:
    folder_paths.add_model_folder_path(MODEL_FOLDER_NAME, MODEL_DIR)


@contextmanager
def _omni_import_context():
    if not VENDOR_DIR.exists():
        raise FileNotFoundError(
            "OmniShotCut source not found. Expected folder: "
            f"{VENDOR_DIR}"
        )

    vendor_path = str(VENDOR_DIR)
    old_cwd = os.getcwd()
    if vendor_path not in sys.path:
        sys.path.insert(0, vendor_path)
        original_index = None
    else:
        original_index = sys.path.index(vendor_path)
        sys.path.pop(original_index)
        sys.path.insert(0, vendor_path)

    os.chdir(vendor_path)
    try:
        yield
    finally:
        os.chdir(old_cwd)
        try:
            sys.path.remove(vendor_path)
        except ValueError:
            pass
        if original_index is not None:
            sys.path.insert(original_index, vendor_path)


def _load_omni_modules():
    global _OMNI_MODULES
    with _OMNI_LOCK:
        if _OMNI_MODULES is not None:
            return _OMNI_MODULES

        saved_modules = {}
        for module_name in list(sys.modules):
            if module_name in _OMNI_ROOT_MODULES or module_name.startswith(
                tuple(root + "." for root in _OMNI_ROOT_MODULES)
            ):
                saved_modules[module_name] = sys.modules.pop(module_name)

        with _omni_import_context():
            inference = importlib.import_module("test_code.inference")
            labels = importlib.import_module("config.label_correspondence")

        omni_modules = {}
        for module_name in list(sys.modules):
            if module_name in _OMNI_ROOT_MODULES or module_name.startswith(
                tuple(root + "." for root in _OMNI_ROOT_MODULES)
            ):
                omni_modules[module_name] = sys.modules.pop(module_name)

        sys.modules.update(saved_modules)
        _OMNI_MODULES = (inference, labels, omni_modules)
        return inference, labels, omni_modules


@contextmanager
def _omni_modules_context(omni_modules):
    saved_modules = {}
    for module_name in omni_modules:
        if module_name in sys.modules:
            saved_modules[module_name] = sys.modules[module_name]

    sys.modules.update(omni_modules)
    try:
        yield
    finally:
        for module_name in omni_modules:
            sys.modules.pop(module_name, None)
        sys.modules.update(saved_modules)


def _load_model(checkpoint_path, use_cache):
    checkpoint_path = os.path.abspath(os.path.expanduser(checkpoint_path.strip()))
    if not checkpoint_path:
        raise ValueError("checkpoint_path is empty.")
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if use_cache:
        with _CACHE_LOCK:
            cached = _MODEL_CACHE.get(checkpoint_path)
            if cached is not None:
                return cached

    inference, _labels, omni_modules = _load_omni_modules()
    with _omni_import_context(), _omni_modules_context(omni_modules):
        model, model_args = inference.load_model(checkpoint_path)

    if use_cache:
        with _CACHE_LOCK:
            _MODEL_CACHE[checkpoint_path] = (model, model_args)

    return model, model_args


def _video_to_path(video):
    if video is None:
        raise ValueError("video is empty. Connect ComfyUI Load Video output to this node.")

    if isinstance(video, (str, os.PathLike)):
        video_path = os.path.abspath(os.path.expanduser(str(video)))
        if not os.path.isfile(video_path):
            raise FileNotFoundError(f"Video not found: {video_path}")
        return video_path, None

    get_stream_source = getattr(video, "get_stream_source", None)
    if callable(get_stream_source):
        source = get_stream_source()
        if isinstance(source, (str, os.PathLike)):
            video_path = os.path.abspath(os.path.expanduser(str(source)))
            if not os.path.isfile(video_path):
                raise FileNotFoundError(f"Video not found: {video_path}")
            return video_path, None

    save_to = getattr(video, "save_to", None)
    if not callable(save_to):
        raise TypeError("Unsupported VIDEO input. Please use ComfyUI Load Video.")

    temp_dir = tempfile.gettempdir()
    fd, temp_path = tempfile.mkstemp(prefix="omnishotcut_", suffix=".mp4", dir=temp_dir)
    os.close(fd)
    try:
        save_to(temp_path)
    except Exception:
        try:
            os.remove(temp_path)
        except OSError:
            pass
        raise

    return temp_path, temp_path


def _label_name(mapping, label):
    reverse = {int(v): str(k) for k, v in mapping.items()}
    return reverse.get(int(label), str(label))


def _build_result(video_path, pred_ranges, pred_intra_labels, pred_inter_labels, fps, labels, mode):
    if mode == "clean_shot":
        general_type_idx = labels.unique_intra_label_mapping["general"]
        effective_indices = [
            idx for idx, label in enumerate(pred_intra_labels)
            if int(label) == int(general_type_idx)
        ]
        pred_ranges = [pred_ranges[idx] for idx in effective_indices]
        pred_intra_labels = [pred_intra_labels[idx] for idx in effective_indices]
        pred_inter_labels = [pred_inter_labels[idx] for idx in effective_indices]

    shots = []
    for idx, frame_range in enumerate(pred_ranges):
        start_frame = int(frame_range[0])
        end_frame = int(frame_range[1])
        intra_label = int(pred_intra_labels[idx]) if idx < len(pred_intra_labels) else -1
        inter_label = int(pred_inter_labels[idx]) if idx < len(pred_inter_labels) else -1
        shots.append(
            {
                "index": idx,
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_time": round(start_frame / fps, 6) if fps > 0 else 0.0,
                "end_time": round(end_frame / fps, 6) if fps > 0 else 0.0,
                "intra_label": _label_name(labels.unique_intra_label_mapping, intra_label),
                "inter_label": _label_name(labels.unique_inter_label_mapping, inter_label),
            }
        )

    return {
        "video_path": video_path,
        "fps": float(fps),
        "shot_count": len(shots),
        "mode": mode,
        "shots": shots,
    }


class OmniShotCutAnalyzeVideo:
    @classmethod
    def INPUT_TYPES(cls):
        checkpoint_names = folder_paths.get_filename_list(MODEL_FOLDER_NAME)
        if not checkpoint_names:
            checkpoint_names = ["OmniShotCut_ckpt.pth"]
        return {
            "required": {
                "video": ("VIDEO",),
                "checkpoint_name": (checkpoint_names,),
                "mode": (["clean_shot", "default"], {"default": "clean_shot"}),
                "num_context_frames": (
                    "INT",
                    {"default": 0, "min": 0, "max": 200, "step": 1},
                ),
                "use_cache": ("BOOLEAN", {"default": True}),
            }
        }

    RETURN_TYPES = ("STRING", "INT", "FLOAT")
    RETURN_NAMES = ("result_json", "shot_count", "fps")
    FUNCTION = "analyze"
    CATEGORY = "video/analysis"

    def analyze(self, video, checkpoint_name, mode, num_context_frames, use_cache):
        video_path, temp_path = _video_to_path(video)
        inference, labels, omni_modules = _load_omni_modules()
        checkpoint_path = folder_paths.get_full_path_or_raise(
            MODEL_FOLDER_NAME,
            checkpoint_name,
        )
        model, model_args = _load_model(checkpoint_path, bool(use_cache))

        try:
            with _omni_import_context(), _omni_modules_context(omni_modules):
                pred_ranges, pred_intra_labels, pred_inter_labels, _video_np_full, fps = (
                    inference.single_video_inference(
                        video_path=video_path,
                        model=model,
                        model_args=model_args,
                        num_context_frames=int(num_context_frames),
                    )
                )
        finally:
            if temp_path is not None:
                try:
                    os.remove(temp_path)
                except OSError:
                    pass

        result = _build_result(
            video_path=video_path,
            pred_ranges=pred_ranges,
            pred_intra_labels=pred_intra_labels,
            pred_inter_labels=pred_inter_labels,
            fps=float(fps),
            labels=labels,
            mode=mode,
        )
        result_json = json.dumps(result, ensure_ascii=False, indent=2)
        return (result_json, int(result["shot_count"]), float(result["fps"]))


NODE_CLASS_MAPPINGS = {
    "OmniShotCutAnalyzeVideo": OmniShotCutAnalyzeVideo,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "OmniShotCutAnalyzeVideo": "OmniShotCut Analyze Video",
}
