# Fall Detection Model Performance Investigation Report

## Executive Summary

This report describes the investigation framework for the privacy-preserving fall detection pipeline: pose estimation to anonymous keypoints, feature extraction, and LSTM/CNN classification helpers. The repository does **not** ship a measured detection-rate table on a held-out clinical dataset. Use `src/performance_analysis.py` with your labeled sequences to compute sensitivity, specificity, and related scores.

## 1. Introduction

### 1.1 Project Overview
The system uses MediaPipe pose estimation to produce skeleton views for monitoring without storing faces. OpenCV handles capture; Streamlit (and an optional Next.js frontend) surfaces alerts and status.

### 1.2 Investigation Objectives
- Analyze model behavior across lighting, occlusion, and motion regimes
- Categorize failure modes (missed falls vs false alarms vs class confusion)
- Align evaluation with healthcare priorities (sensitivity first)
- Recommend concrete next experiments, not invented benchmark numbers

## 2. System Architecture

### 2.1 Privacy-Preserving Design
```
Video Input → MediaPipe Pose → Skeleton Keypoints → Feature Extraction → ML Classification
     ↓              ↓                ↓                    ↓                ↓
  OpenCV       Anonymous       Pose landmarks      Movement         Fall Risk
  Capture      Processing      (no faces)          Patterns         Assessment
```

### 2.2 Key Components
- **Pose Estimation**: MediaPipe skeleton landmarks
- **Feature Extraction**: Body proportions, center of mass, stability-oriented features
- **ML Model**: LSTM/CNN helpers for temporal sequences (`src/model_training.py`)
- **Real-time Path**: Capture → inference → alert helpers (`src/realtime_inference.py`)
- **Evaluation**: Confusion-matrix and healthcare-oriented metrics (`src/performance_analysis.py`)

## 3. How to Obtain Metrics

Run the analysis module against labeled data you control. Typical outputs include accuracy, sensitivity, specificity, precision, F1, and failure-case buckets. Do not treat demo UI charts as evaluation results.

Suggested workflow:
1. Prepare sequences and labels under a local `data/` directory
2. Train or load a model via `src/model_training.py`
3. Evaluate with `src/performance_analysis.py`
4. Inspect failure cases by lighting, occlusion, and motion speed

## 4. Failure Investigation Framework

### 4.1 Failure Categories
- **Missed falls**: False negatives, highest patient-safety cost
- **False alarms**: False positives, alert-fatigue risk
- **Class confusion**: Normal vs high-risk posture mix-ups

### 4.2 Environmental Factors to Probe
| Factor | What to check |
|--------|----------------|
| Lighting | Low light / glare effects on pose confidence |
| Camera angle | Extreme pitch/yaw reducing landmark quality |
| Occlusion | Partial body out of frame or blocked |
| Movement speed | Fast motion blur vs slow controlled descents |

### 4.3 Sequence Characteristics
Compare short, medium, and longer temporal windows when computing metrics; fall signatures are often velocity/acceleration driven.

## 5. Healthcare-Oriented Checks

Design goals for evaluation (targets you set for your deployment, not claims about this repo):
- Prioritize sensitivity so real falls are less likely to be missed
- Track false-positive rate and alert cooldown behavior for staff load
- Measure end-to-end processing time on your hardware
- Keep an audit log of decisions when integrating with care workflows

Privacy posture of the code path: pose landmarks rather than facial recognition or raw-video retention by default.

## 6. Recommendations

### High priority
1. Adaptive confidence thresholds under poor lighting
2. Occlusion-aware or multi-view capture where feasible
3. Explicit velocity/acceleration fall signatures
4. Whitelist/filter common non-fall rapid motions

### Medium term
1. Ensemble or voting across LSTM and CNN heads
2. Stronger data augmentation for lighting and angle variation
3. Lightweight A/B comparison of model checkpoints in analysis code

### Longer term
1. Federated or multi-site training with privacy constraints
2. Risk prediction before an incident, not only detection after motion onset

## 7. Conclusion

The codebase provides a privacy-first fall-risk pipeline and an investigation toolkit. Performance numbers belong to evaluations you run on your data; keep demo UIs labeled as illustrative.

## Appendices

### Technical notes
- **Model helpers**: LSTM / CNN architectures in `src/model_training.py`
- **Input pattern**: temporal sequences of pose landmarks / derived features
- **Output pattern**: multi-class risk labels (e.g., normal / high-risk / fall)
- **Privacy**: pose estimation path; no facial recognition module

### Investigation methodology
- Systematic failure categorization and root-cause notes
- Continuous metric tracking once you wire production logging
- Healthcare-oriented scorecards via the analysis helpers
