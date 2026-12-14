# Smart Posture Monitoring with Yoga and Exercise Recommendation

College EDI project (group project). This repository holds the **machine-learning part**:
detect body landmarks with MediaPipe, turn them into joint-angle features, classify the
yoga pose with a Random Forest, and give posture-correction feedback for Tree Pose.

## How it works
1. **MediaPipe Pose** finds 33 body landmarks in an image or webcam frame.
2. `features.py` converts landmarks into 2D joint angles (elbow, shoulder, hip, knee),
   torso lean, hip tilt and joint visibility. Left/right angles are turned into
   "larger / smaller" values so a raised left leg and a raised right leg look the same.
3. `train_model.py` trains a **Random Forest** on the Kaggle yoga-pose dataset
   (tree, downdog, goddess, plank, warrior2), removes duplicate images, and saves
   `pose_model.joblib` plus report charts in `charts/`.
4. `webcam_predict.py` predicts the pose live, smoothed over the last 10 frames,
   and shows "unsure" when confidence is below 60%.
5. Correction rules (`feedback.py`, `webcam_feedback.py`) judge Tree Pose form and show
   messages such as "Straighten your standing leg". `recommend.py` maps each message
   to suggested exercises.

## Setup (Windows)
Use Python 3.11 (MediaPipe's `solutions` API needs it).

    py -3.11 -m venv venv
    venv\Scripts\activate
    python -m pip install -r requirements.txt

If you get a MediaPipe DLL error when training, make sure `import mediapipe` is the
first import in the script.

## Run
| Task | Command |
|---|---|
| Train the model and make charts | `python train_model.py` |
| Live pose prediction | `python webcam_predict.py` |
| Live prediction + posture feedback | `python webcam_feedback.py` |
| Record your own examples (other, tadasana, utkatasana) | `python collect_poses.py other` |

Recordings are saved in `collected_data/`. `train_model.py` adds them automatically,
so after recording run `python train_model.py` again.

## Results (Kaggle test split, duplicates removed)
- Tree vs not-tree: about 100% accuracy on 337 test images
- All 5 poses: about 99% accuracy
- 1,499 rows had 178 repeats inside train and 36 test images identical to train images;
  these were removed (1,194 rows kept) and accuracy stayed about the same.

## Limitations
- The Kaggle dataset has clean, single-person photos, so high accuracy does not
  guarantee the same results on every webcam, room or camera angle.
- The dataset only has 5 poses. Without an "other" class the model names one of the 5
  poses for any body position; record "other" examples with `collect_poses.py` to fix this.
- The model says which pose it is, not whether it is good. Form is judged by simple
  angle rules whose thresholds come from the dataset's angle ranges. They are
  heuristics, not validated by a yoga expert, and assume a front-facing camera.
- Exercise suggestions are general guidance, not medical advice.
