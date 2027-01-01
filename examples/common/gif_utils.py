# CUDA MPC: A GPU-Native Solver for Model Predictive Control
# https://github.com/Robora-Lab/CUDA-MPC
# Copyright (c) 2026 Babak Akbari and Melissa Greeff
# Licensed under the MIT License (see LICENSE). If you use this code in your research, please cite:
# B. Akbari and M. Greeff, "CUDA MPC: A GPU-Native Solver for Model Predictive Control,"
# arXiv:2608.03051, 2026.

"""Clean GIF writer that avoids Pillow 8.x delta-palette artifacts.
Uses ffmpeg 2-pass palettegen/paletteuse when available (crisper colors, smaller files,
zero transparency glitches), with a safe Pillow fallback (disposal=2, optimize=False).
"""

import os
import shutil
import subprocess
import tempfile
import numpy as np
from PIL import Image


def save_clean_gif(fig, animate_fn, frame_indices, output_path, fps=15):
    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    ffmpeg = shutil.which("ffmpeg")

    if ffmpeg:
        with tempfile.TemporaryDirectory(prefix="cuda_mpc_gif_") as tmpdir:
            for k, idx in enumerate(frame_indices):
                animate_fn(idx)
                fig.canvas.draw()
                buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3]
                Image.fromarray(buf).save(os.path.join(tmpdir, f"f_{k:05d}.png"))

            pal = os.path.join(tmpdir, "palette.png")
            pattern = os.path.join(tmpdir, "f_%05d.png")
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-framerate", str(fps), "-i", pattern,
                 "-vf", "palettegen=stats_mode=diff", pal],
                check=True,
            )
            # The palette only comes close to white: make its lightest color white, for a clean background
            colors = np.array(Image.open(pal).convert("RGBA"))
            lightest = np.unravel_index(np.argmax(colors[..., :3].sum(-1).astype(int) * (colors[..., 3] > 0)), colors.shape[:2])
            colors[lightest] = 255
            Image.fromarray(colors).save(pal)
            subprocess.run(
                [ffmpeg, "-y", "-v", "error", "-framerate", str(fps), "-i", pattern, "-i", pal,
                 "-lavfi", "paletteuse=dither=none:diff_mode=rectangle", output_path],
                check=True,
            )
        return

    # Safe Pillow fallback (no broken delta transparency optimization)
    frames = []
    for idx in frame_indices:
        animate_fn(idx)
        fig.canvas.draw()
        buf = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)[:, :, :3]
        frames.append(Image.fromarray(buf).convert("P", palette=Image.ADAPTIVE))
    if frames:
        frames[0].save(
            output_path,
            save_all=True,
            append_images=frames[1:],
            duration=int(round(1000.0 / fps)),
            loop=0,
            disposal=2,
            optimize=False,
        )

