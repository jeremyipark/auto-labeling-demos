# robotics_action_labeling

The object and action vocabularies are discovered: Qwen 4 proposes them from a handful of
BridgeData V2 episodes, a reviewed map corrects its action merges, and SAM 3.1 + Qwen 4
segment, name, and timeline-label the clip. A few rules are still written by hand (see
[Hand-written parts](#hand-written-parts)). Both
[`sam3.1`](https://vlm.run/gateway/models/facebook-sam3.1) and
[`qwen4-35b-a3b`](https://vlm.run/gateway/models/qwen-qwen4-35b-a3b) run through the
[VLM Run Gateway](https://www.vlm.run/gateway), for **$0.02 per 15.2 s clip** (plus
$0.012 once to discover and consolidate the vocabulary across 6 episodes).

<p align="center">
  <img src="readme_images/thumbnail.png" width="600" alt="Action Labeling with Qwen 4 on BridgeData V2: segmented toy kitchen tabletop with masks and a full-width Action Timeline below; $0.02 for a 15.2 s video (masks and actions using SAM 3.1 + Qwen 4)">
  <br>
  <sub>Data: <a href="https://rail-berkeley.github.io/bridgedata/">BridgeData V2</a> (CC BY 4.0), Walke et al., <a href="https://arxiv.org/abs/2308.12952">arXiv:2308.12952</a></sub>
</p>

## Pipeline

1. **Vocabulary discovery (`discover_vocab.py`)**: Qwen 4 watches multiple BridgeData V2
   episodes at 2.5 fps with no class names supplied, merges synonyms into canonical lists,
   and keeps only objects seen in at least 2 clips (filtering out single-clip noise). The
   action list comes from a reviewed map (see [Hand-written parts](#hand-written-parts)). The
   frozen vocabulary is written to `data/cache/vocab/frozen_vocab.json`.
2. **Segmentation (`main.py`)**: SAM 3.1 tracks the frozen canonical objects at 5 fps.
3. **Track naming (`main.py`)**: Qwen 4 labels every linked track from unoccluded crops
   using the frozen object vocabulary (majority vote across up to 9 crops per track).
4. **Action labeling (`main.py`)**: Three Qwen 4 passes over 38 timestamped image frames
   (2.5 fps), constrained to the frozen actions and non-arm objects. The label for each
   0.4 s slice is the majority vote across the three passes, so one unstable pass can't
   change the timeline by itself. Post-processing then enforces full contiguous coverage
   and readable timeline blocks.

| Step | Model | Cost |
|---|---|---|
| Vocabulary discovery + consolidation (once, 6 episodes / 8 clips) | `qwen/qwen4-35b-a3b` | $0.0120 |
| Object masks (76 frames @ 5 fps, 10 discovered prompts) | `facebook/sam3.1` | $0.0100 |
| Track naming (every linked track, up to 9 unoccluded crops each) | `qwen/qwen4-35b-a3b` | $0.0073 |
| Action labels (38 timestamped frames @ 2.5 fps, 3 passes) | `qwen/qwen4-35b-a3b` | $0.0029 |

## Hand-written parts

Discovery doesn't use a hand-written class list, but these parts of the code do:

- **Robot arm recognition.** `label_actions` and `ground_objects` find the arm by the words
  `arm`, `gripper`, and `robot` in the class name, so the arm is kept out of the labeler's
  object list.
- **Mask colors.** `COLORS`, `PLATE_BGR` (medium green), `POT_BGR` (mid gray), and
  `CROISSANT_BGR` (golden brown) in `main.py` fix the colors of the arm, croissant, bread,
  plate, pot, and stove.
- **Consolidation examples.** The object-merge prompt in `discover_vocab.py` includes the
  example words `mug`, `coffee mug`, and `plate`.
- **Display classes.** `DISPLAY_CLASSES` in `main.py` picks which classes the clean video draws.
- **Action list.** `REVIEWED_ACTION_MAP` in `discover_vocab.py` replaces Qwen's action merges:
  `move` is split out of `approach` and `lift`, and `push`, `close`, and `wait` are dropped.
  It's recorded in `frozen_vocab.json` under `action_review`.
- **Thresholds.** At least 2 clips per object, up to 9 crops per track, 3 labeling passes
  voted per 0.4 s slice, and a 0.5 s minimum step.
- **Scene text.** The action prompt describes the scene as "a single robot arm working on a
  tabletop."
- **Cleanup rules.** `sanitize_steps` merges short blocks, merges repeated labels, and
  stretches the last step to the end of the clip.

## Run it

1. Get an API key at [app.vlm.run](https://app.vlm.run/sign-in) and put it in a `.env` at the repo root:

   ```bash
   cp ../.env.example ../.env   # then paste your key after VLMRUN_API_KEY=
   ```

2. Create the environment:

   ```bash
   conda env create -f environment.yml
   conda activate robotics_action_labeling
   ```

3. Download a small batch of BridgeData V2 episodes (2730–2735, camera 0, plus extra views
   of 2732) from the
   [BridgeData V2 LeRobot copy on Hugging Face](https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot):

   ```bash
   for ep in 2730 2731 2732 2733 2734 2735; do
     curl -L -o "data/input/bridge${ep}_cam0.mp4" \
       "https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot/resolve/main/videos/chunk-002/observation.images.image_0/episode_00${ep}.mp4"
   done
   for cam in 1 2; do
     curl -L -o "data/input/bridge2732_cam${cam}.mp4" \
       "https://huggingface.co/datasets/IPEC-COMMUNITY/bridge_orig_lerobot/resolve/main/videos/chunk-002/observation.images.image_${cam}/episode_002732.mp4"
   done
   ```

4. Discover and freeze the vocabulary once, then label and render:

   ```bash
   python discover_vocab.py
   python main.py
   ```

The clean render (main task classes only), `bridge2732_cam0_action_labeling_debug_all_masks.mp4`
(every discovered class), `actions.json`, `naming.json`, and `frozen_vocab.json` land in
`data/output/`. The classes drawn in the clean render are set by `DISPLAY_CLASSES` in `main.py`.
Gateway replies are cached under `data/cache/`, so re-runs are free.

This demo uses the SAM 3.1 helpers in [`robotics_multiview/src/`](../robotics_multiview/src/),
so keep both folders side by side.
