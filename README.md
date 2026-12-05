# Autonomous Cars Simulation (ML)

A small behavioral-cloning project for self-driving cars: a Keras model is trained on driving-log images from the Udacity self-driving car simulator to predict steering angle, and `drive.py` serves the trained model to the simulator in autonomous mode.

## How it works

1. `self-driving .ipynb` loads `driving_log.csv` and the center/left/right camera images, applies a steering correction (+/-0.3) for the side cameras, takes the green channel, resizes to 100x100 and adds horizontally flipped copies (angle negated). Data is split 80/20.
2. The notebook trains models with mean squared / absolute error on steering angle: a dense network (saved as `model.h5`) and a small CNN (saved as `Saved_model.h5`). It also contains an experimental VGG19 cell.
3. `drive.py` runs a Flask + python-socketio (eventlet) server on port 4567. For each telemetry message from the simulator it predicts a steering angle from the center camera image and uses a simple PI controller to hold a target speed of 9. Optionally it records the frames of the run to a folder.

## Tech stack

| Area | Tools |
|---|---|
| Training | Python, TensorFlow/Keras, OpenCV, pandas, NumPy, scikit-learn, matplotlib |
| Serving to simulator | python-socketio, eventlet, Flask, Pillow, h5py |
| Data / simulator | Udacity self-driving car simulator (driving log + `IMG` folder) |

## Project structure

```
drive.py              # socketio server that drives the car using a saved .h5 model
self-driving .ipynb   # data prep, training and evaluation notebook
```

## Setup & run

There is no requirements file; install the libraries listed above (the notebook was written for Kaggle).

1. Record or obtain training data with the Udacity simulator (`driving_log.csv` plus `IMG/`). The notebook expects it at `../input/autonomouscarsdataset/dataset/`; edit the paths in the notebook for your setup.
2. Run the notebook and save the model as `model.h5`.
3. Start the simulator in autonomous mode, then run:
   ```
   python drive.py model.h5 [optional_image_folder]
   ```
   Note: the optional image folder is deleted and recreated if it already exists.

## Known limitations

- `drive.py` passes the raw simulator frame to the model without the notebook's preprocessing (green channel, 100x100 resize), so shapes will not match the notebook-trained models until preprocessing is added.
- The data-preparation loop in the notebook only keeps the last camera image per log row.
- No dependency pinning, tests or sample data; `drive.py` uses the legacy `socketio.Middleware` API and older Keras behavior.
- Dataset and trained models are not included in the repo.
