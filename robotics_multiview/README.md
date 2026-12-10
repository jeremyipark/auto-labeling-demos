# robotics_multiview

Auto-labels four time-synced cameras on a two-armed robot, with one color per class across
all views. When one camera misses an object the others see, Qwen boxes it and SAM masks it
again. Runs on [`sam3.1`](https://vlm.run/gateway/models/facebook-sam3.1) and
[`qwen3.8-27b`](https://vlm.run/gateway/models/qwen-qwen3.8-27b) through the
[VLM Run Gateway](https://www.vlm.run/gateway), for $0.61 per 64 s of video (4 cameras × 16 s).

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
   python main.py      # downloads the 4 camera videos, labels them, renders the video
   python diagram.py   # the flowchart above (needs Google Chrome)
   ```

The video lands in `data/output/`. Replies are cached, so re-runs are free.
