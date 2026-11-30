# rawSignalsASD

rawSignalsASD investigates how wearable sensor signals can help detect and anticipate aggressive behavior in children with autism spectrum disorder (ASD). The repository contains the research pipeline, from aligning raw sensor streams and defining behavioral labels to training temporal models and analyzing their predictions.

## Signal processing and dataset construction

- **Synchronize three sensor streams.** Use accelerometer timestamps as the reference and interpolate electrodermal activity (EDA) and blood volume pulse (BVP) onto the same timeline. Keep behavioral annotations aligned with the signals by participant and session.
- **Explore ways to handle sensor noise.** The preprocessing utilities include outlier analysis, clipping, rolling averages, and low-pass filtering. Plotting utilities support inspection of individual sessions and signal windows.
- **Build labeled windows.** Divide each session into configurable time bins and build observation windows and prediction horizons. Use the annotations to label future episodes, episode onset in selected variants, or the current phase of an episode.

Start with [signal alignment](binary_approach/resample_dataset.py), [binary window construction](binary_approach/data_utils.py), or [multiclass preprocessing and labeling](multiclass_approach/data_utils.py).

## Detection and prediction models

| Approach | Question | Implemented variants |
| --- | --- | --- |
| **Binary prediction** | Will an episode occur within the prediction horizon? | EEGNet–LSTM models using sensor signals alone or with observed episode history, variants focused on episode onset, and separate classifiers for the `SIB`, `AGG`, and `ED` annotations. |
| **Multiclass detection and prediction** | Is the child in a calm window, approaching an episode, or already in an active episode? | EEGNet–LSTM and autoregressive EEGNet models. The labeler gives an active episode priority over a future episode. |

See the [binary architectures](binary_approach/models.py) and the [multiclass architectures](multiclass_approach/models.py).

## Experimental design and model analysis

- **Generalization across people and sessions.** The training code supports population and person-dependent experiments, hybrid training in the binary branch, and within-domain transfer learning in the multiclass branch. Depending on the experiment, evaluation holds out parts of a session, entire sessions, or participants.
- **Sensor and label comparisons.** Experiment configurations can remove a sensor stream, isolate one stream, or include previously observed episodes in selected binary variants. The code also provides class weighting and dummy-classifier baselines.
- **Performance and interpretation.** The analysis code includes ROC AUC, F1, class-level reports, confusion matrices, and threshold sweeps. The multiclass analysis also implements Integrated Gradients to inspect which inputs contribute to individual predictions.

| Start here | What to review |
| --- | --- |
| [Binary training](binary_approach/train.py) and [multiclass training](multiclass_approach/train.py) | How experiments assemble datasets, split observations, fit models, and record metrics. |
| [Binary baselines](binary_approach/baseline_models.py) and [binary model analysis](binary_approach/models_analysis.py) | Reference classifiers and evaluation of trained models. |
| [Multiclass evaluation](multiclass_approach/test.py) and [evaluation metrics](multiclass_approach/evaluation_utils.py) | Threshold analysis, confusion matrices, and input attributions. |
| [Binary experiment entry point](binary_approach/main.py) and [multiclass experiment entry point](multiclass_approach/main.py) | Available configurations for sensors, window lengths, label definitions, and evaluation protocols. |

## Dataset availability

The dataset is not included in this repository to protect the privacy of the children who participated in the study. Reproducing the training and evaluation requires access to the annotated sensor data, with recordings grouped by participant and session. Both training pipelines expect a combined 32 Hz CSV containing participant and session IDs, timestamps in milliseconds, the five sensor channels, and behavioral annotations.
