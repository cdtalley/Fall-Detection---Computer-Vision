# Privacy-Preserving Fall Risk Detection System

This project detects high-risk postures and potential falls from camera video while keeping the stored view anonymous: each frame is reduced to pose landmarks (a skeleton), not a face or raw video. From those keypoints, feature extraction and LSTM/CNN classifiers score risk, and a Streamlit dashboard can show the skeleton feed and alerts. The repo ships the CV/ML pipeline, analysis helpers, and demos; CI checks dependency hygiene and does not publish a measured fall-detection rate. Research and demonstration software. Not a clinical product.

## Design goals

The system uses pose estimation to create anonymous skeleton views while still enabling effective monitoring:

- **Privacy-Preserving Architecture**: Uses MediaPipe pose estimation to convert video to anonymous keypoints
- **Real-time Processing**: Processes video streams with sub-second latency targets
- **Healthcare-Focused ML**: Optimized for sensitivity over specificity to reduce missed falls
- **Model Investigation Framework**: Systematic analysis of failure cases and performance degradation
- **Monitoring**: dashboard and alert system

## System Architecture

```
Video Input → Pose Estimation → Feature Extraction → ML Classification → Alert System
     ↓              ↓                ↓                ↓              ↓
  OpenCV       MediaPipe        Keypoint         LSTM/CNN      Streamlit
  Capture      Skeleton         Analysis         Model         Dashboard
```

## Key Features

### 1. Privacy-First Design
- **No facial recognition**: Only movement patterns analyzed
- **Anonymous processing**: No identifying features stored
- **Skeleton-only data**: Pose keypoints provide movement data without privacy concerns

### 2. Healthcare-Specific Optimizations
- **High sensitivity**: Prioritizes detecting real falls over false alarms
- **Alert fatigue analysis**: Balances safety with notification management
- **Environmental robustness**: Handles varying lighting and occlusion conditions

### 3. Real-time Performance
- **Low-latency processing**: Designed for near-real-time healthcare response
- **Live monitoring**: Real-time dashboard with performance metrics
- **Alert system**: Immediate notification of high-risk movements

### 4. Model Investigation Capabilities
- **Failure case analysis**: Systematic investigation of misclassifications
- **Performance drift detection**: Monitors model degradation over time
- **Model comparison helpers**: Compare model versions and configurations in analysis code

## Evaluation

This repository does **not** include evaluated detection-rate metrics on a held-out clinical dataset. Use `src/performance_analysis.py` (and your own labeled data) to compute sensitivity, specificity, and related scores. Do not treat demo UI numbers as measured results.

## Technical Stack

- **Computer Vision**: OpenCV, MediaPipe
- **Machine Learning**: TensorFlow, Scikit-learn
- **Real-time Processing**: OpenCV video capture
- **Dashboard**: Streamlit
- **Frontend demo**: Next.js (optional)
- **Data Analysis**: Pandas, NumPy
- **Visualization**: Matplotlib, Seaborn

## Project Structure

```
Fall-Detection---Computer-Vision/
├── README.md
├── LICENSE
├── requirements.txt
├── quick_start.py
├── .github/workflows/ci.yml
├── tests/
│   └── test_requirements.py
├── notebooks/
│   └── Fall_Risk_Detection_Analysis.ipynb
├── src/
│   ├── data_processing.py
│   ├── model_training.py
│   ├── realtime_inference.py
│   ├── performance_analysis.py
│   ├── dataset_integration.py
│   ├── demo_processor.py
│   └── create_demo_video.py
├── streamlit_app/
│   └── realtime_fall_detection.py
├── frontend/                           # Next.js demo UI
├── reports/
│   └── Model_Performance_Investigation.md
├── data/                               # optional local datasets (not shipped)
└── models/                             # optional trained weights (not shipped)
```

## Quick Start

### Minimal CI check
```bash
python -m venv .venv && source .venv/bin/activate
pip install pytest
pytest tests/test_requirements.py -q
```

### Full installation
```bash
git clone https://github.com/cdtalley/Fall-Detection---Computer-Vision.git
cd Fall-Detection---Computer-Vision
pip install -r requirements.txt
```

Notebooks and the Streamlit/OpenCV stack need the packages in `requirements.txt` (OpenCV, MediaPipe, TensorFlow, and related deps).

### Run Real-time Demo
```bash
cd streamlit_app
streamlit run realtime_fall_detection.py
```

### Train Custom Model
```bash
python src/model_training.py --data_path ./data --epochs 100
```

## Model Investigation

`src/performance_analysis.py` and `reports/Model_Performance_Investigation.md` describe how to investigate failure modes (lighting, occlusion, rapid motion) and what to prioritize next. Qualitative focus areas from that framework:

- Lighting sensitivity for pose estimation
- Partial-body occlusion
- Temporal velocity/acceleration signatures of falls
- False positives during rapid normal movement

Recommendations that follow from that analysis include adaptive lighting handling, multi-view or occlusion-aware processing, velocity-based fall signatures, and activity-pattern filtering for common non-fall motions.

## Healthcare Application Considerations

### Privacy design
- **Pose-only processing**: Prefer skeleton keypoints over identifiable imagery
- **Data minimization**: Retain only essential movement features when logging
- **Audit trail**: Log system decisions and alerts for review

### Clinical integration (design intent)
- **Alert triage**: Prioritized notification by risk level
- **Staff workflow**: Fit existing care protocols where possible
- **False-alarm management**: Filtering to reduce alert fatigue

### Performance targets (design goals, not measured results here)
- Fast response for critical alerts
- Continuous monitoring availability
- High sensitivity prioritized over specificity

## Technical Deep Dive

### Pose Estimation Pipeline
```python
def extract_privacy_safe_features(frame):
    """
    Convert video frame to anonymous pose keypoints
    - No facial recognition
    - No identifying features stored
    - Only movement patterns analyzed
    """
    with mp_pose.Pose() as pose:
        results = pose.process(frame)
        keypoints = extract_keypoint_coordinates(results)
        return normalize_and_feature_extract(keypoints)
```

### Healthcare-Specific Evaluation
```python
def evaluate_healthcare_model(y_true, y_pred):
    """
    Healthcare-focused evaluation:
    - Prioritize sensitivity (don't miss real falls)
    - Analyze alert fatigue potential
    - Cost-benefit analysis of false positives
    """
    sensitivity = calculate_sensitivity(y_true, y_pred)
    alert_fatigue_score = analyze_alert_patterns(y_pred)
    return healthcare_optimization_metrics(sensitivity, alert_fatigue_score)
```

## Future Enhancements

1. **Multi-Camera Fusion**: Combine multiple viewpoints for better coverage under occlusion
2. **Edge Computing**: Deploy models on edge devices for reduced latency
3. **Federated Learning**: Train across facilities while preserving privacy
4. **Predictive Analytics**: Identify fall-risk patterns before incidents occur

## Contact & Collaboration

Areas covered: privacy-preserving computer vision, model failure analysis, and real-time healthcare monitoring.

Contact: [linkedin.com/in/drake-talley](https://www.linkedin.com/in/drake-talley)

## License

MIT License. See [LICENSE](LICENSE).
