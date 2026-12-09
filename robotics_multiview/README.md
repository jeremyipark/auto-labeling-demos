# robotics_multiview

Auto-labels four time-synced cameras on a two-armed robot setting a breakfast table:
overhead, low, left wrist and right wrist. Nine classes (robot arm, toaster, plate, bowl,
cereal box, cup, bread, spoon, apple) are masked in every frame of every camera, and each
class keeps one color across all four views. Where one camera misses an object that the
others see, Qwen boxes it in that camera and SAM masks it again from the box.

Masks come from [`sam3.1`](https://vlm.run/gateway/models/facebook-sam3.1) and the boxes and
checks from [`qwen3.8-27b`](https://vlm.run/gateway/models/qwen-qwen3.8-27b), both through
the [VLM Run Gateway](https://www.vlm.run/gateway). The 16 s clip (4 × 240 frames) costs
**$0.42** in total.

<p align="center">
  <img src="readme_images/robotics_multiview_demo_thumbnail.jpg" width="600" alt="Four camera views in a 2x2 grid (overhead, low, left wrist, right wrist), each with colored masks and name tags on the robot arms, plate, bowl, cereal box, cup, bread, spoon and apple, the left wrist holding the cereal box over a cup next to a spoon and the right wrist closing on the apple; a legend at the bottom shows which cameras see each class">
  <br>
  <sub>Data: <a href="https://huggingface.co/datasets/lerobot/FineART">FineART dataset</a> (CC BY 4.0)</sub>
</p>

<p align="center">
  <img src="readme_images/flowchart.png" width="800" alt="Three steps on the low camera: 1, SAM 3.1 masks the scene but misses the cereal box behind the bowl; 2, Qwen draws a box where the cereal box is; 3, SAM masks the cereal box from that box">
</p>

## Run it

1. Get an API key at [app.vlm.run](https://app.vlm.run/sign-in) and put it in a `.env` at the repo root:

   ```bash
   cp ../.env.example ../.env   # then paste your key after VLMRUN_API_KEY=
   ```

2. Create the environment:

   ```bash
   conda env create -f environment.yml
   conda activate robotics_multiview
   ```

3. Run:

   ```bash
   python main.py                       # downloads the 4 camera files, labels, renders the video
   python main.py --stills 0,120,239    # PNGs of these frames instead of the video
   python diagram.py                    # the flowchart above (needs Google Chrome)
   ```

   The first run downloads the episode's four camera files from Hugging Face (~25 MB) into
   `data/input/`. Replies are cached in `data/cache/`, so re-runs are free; `--fresh` ignores them.

## How it works

- **SAM 3.1 per camera.** Each class is tracked by text through the 16 s, 128 frames a call,
  under a few wordings, since the right word differs by camera: "robot arm" finds the arm in
  0 of 240 left-wrist frames and "robotic arm" in 63. The apple is ~25 px from overhead, so
  there it's tracked on overlapping tiles, each upscaled 4×.
- **Qwen checks the extra wordings.** "glass" finds the glass, but also windows and a tray.
  Each track from a non-primary wording gets one yes/no from Qwen on its biggest mask
  (55 tracks checked, 22 dropped).
- **Cross-camera fill.** FineART ships no camera calibration, so masks can't be projected
  between views. Instead, every 5th frame, Qwen is given the objects any camera sees and boxes
  the ones visible in this camera. SAM then looks for each by name in a zoomed crop of the box
  (or masks the box itself, for big objects like the toaster). A fill is kept only if Qwen names
  the new mask the same and the object is also there on the neighboring keyframe
  (about 200 frame-masks added; Qwen's boxes vary a little run to run).
- **Limits.** Qwen points SAM at objects it missed; it doesn't remove SAM's own mistakes. In
  the left wrist, the glass seen from above is labeled "bowl" at times, and both
  models agree on that.

## Output

`data/output/`:

| file | what |
|---|---|
| `fineart_breakfast_multiview_sam31_autolabel.mp4` | the 2×2 grid with masks, tags, a legend lit per camera, and the total cost |
| `diagram_low_030.png` | the flowchart, from the low camera at frame 30 (`--view`, `--frame` pick another) |

## Data

[FineART](https://huggingface.co/datasets/lerobot/FineART) (LeRobot v3), CC BY 4.0: episode
file `chunk-029/file-919`, seconds 22–38, from all four cameras. The four videos share one clock,
so frame *i* of one camera is frame *i* of the others.
