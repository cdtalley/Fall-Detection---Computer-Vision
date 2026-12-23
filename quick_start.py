#!/usr/bin/env python3
"""
Quick Start Script for Privacy-Preserving Fall Detection System

This script demonstrates the complete fall detection pipeline and provides
easy setup instructions for getting started with the system.

Demonstrates the privacy-preserving fall-risk pipeline for local setup and review.
"""

import sys
import os
import time
from pathlib import Path

# Add src to path
sys.path.append('src')

def print_banner():
    """Print the system banner."""
    print("=" * 80)
    print("🏥 PRIVACY-PRESERVING FALL DETECTION SYSTEM")
    print("   Healthcare-Optimized Computer Vision Solution")
    print("=" * 80)
    print()

def check_dependencies():
    """Check if all required dependencies are installed."""
    print("🔍 Checking dependencies...")
    
    required_packages = [
        'opencv-python',
        'mediapipe',
        'tensorflow',
        'streamlit',
        'plotly',
        'scikit-learn',
        'pandas',
        'numpy'
    ]
    
    missing_packages = []
    
    for package in required_packages:
        try:
            __import__(package.replace('-', '_'))
            print(f"  ✅ {package}")
        except ImportError:
            print(f"  ❌ {package} - MISSING")
            missing_packages.append(package)
    
    if missing_packages:
        print(f"\n⚠️  Missing packages: {', '.join(missing_packages)}")
        print("   Install with: pip install -r requirements.txt")
        return False
    
    print("✅ All dependencies installed!")
    return True

def demonstrate_system():
    """Demonstrate the fall detection system capabilities."""
    print("\n🚀 Demonstrating Fall Detection System...")
    
    try:
        # Import our modules
        from src.data_processing import PrivacyPreservingPoseProcessor, create_sample_data
        from src.model_training import FallDetectionModel, generate_synthetic_data
        
        print("✅ Core modules imported successfully")
        
        # Demonstrate pose processing
        print("\n📹 Demonstrating Privacy-Preserving Pose Processing...")
        pose_processor = PrivacyPreservingPoseProcessor()
        sample_keypoints = create_sample_data()
        features = pose_processor.extract_features(sample_keypoints)
        
        print(f"  ✅ Pose estimation working")
        print(f"  ✅ {len(features)} privacy-safe features extracted")
        print(f"  ✅ No identifying information stored")
        
        # Demonstrate model training
        print("\n🧠 Demonstrating Model Training...")
        print("  ⏳ Generating synthetic training data...")
        features_df, labels = generate_synthetic_data(100)  # Small dataset for demo
        
        model = FallDetectionModel(model_type='lstm', sequence_length=30)
        X, y = model.prepare_sequences(features_df, labels)
        
        print(f"  ✅ {len(X)} training sequences prepared")
        print(f"  ✅ Model architecture ready for training")
        
        print("\n✅ System demonstration completed successfully!")
        return True
        
    except Exception as e:
        print(f"❌ Error during demonstration: {str(e)}")
        return False

def show_capabilities():
    """Show the system's key capabilities."""
    print("\n🎯 SYSTEM CAPABILITIES")
    print("=" * 50)
    
    capabilities = [
        "🔒 Privacy-Preserving Design",
        "   - MediaPipe pose estimation (skeleton only)",
        "   - No facial recognition or identifying features",
        "   - Pose-only processing path (not a certified compliance product)",
        "",
        "🏥 Healthcare-Oriented ML",
        "   - Evaluation helpers prioritize sensitivity",
        "   - Specificity / false-alarm analysis utilities",
        "   - Metrics computed on your labeled data (none shipped as claims)",
        "   - Alert fatigue analysis helpers",
        "",
        "⚡ Real-time Processing",
        "   - Live video capture path",
        "   - Immediate alert helpers",
        "   - Streamlit monitoring dashboard",
        "",
        "🔬 Model Investigation",
        "   - Systematic failure case analysis",
        "   - Performance pattern investigation",
        "   - Root cause analysis framework",
        "   - Continuous improvement recommendations",
        "",
        "📊 Monitoring",
        "   - Real-time performance dashboard",
        "   - Alert management helpers",
        "   - Drift / degradation investigation utilities",
        "",
        "🚀 Included Pipelines",
        "   - Training helpers",
        "   - Real-time inference engine",
        "   - Streamlit monitoring dashboard",
        "   - Optional Next.js frontend demo"
    ]
    
    for capability in capabilities:
        print(capability)

def show_usage_instructions():
    """Show how to use the system."""
    print("\n📖 USAGE INSTRUCTIONS")
    print("=" * 50)
    
    instructions = [
        "1. 🚀 Quick Start:",
        "   python quick_start.py",
        "",
        "2. 🧠 Train Model:",
        "   python src/model_training.py",
        "",
        "3. 📹 Real-time Detection:",
        "   python src/realtime_inference.py",
        "",
        "4. 📊 Dashboard:",
        "   cd streamlit_app",
        "   streamlit run realtime_fall_detection.py",
        "",
        "5. 🔬 Performance Analysis:",
        "   python src/performance_analysis.py",
        "",
        "6. 📋 Jupyter Notebook:",
        "   jupyter notebook notebooks/Fall_Risk_Detection_Analysis.ipynb"
    ]
    
    for instruction in instructions:
        print(instruction)

def main():
    """Main function to run the quick start demonstration."""
    print_banner()
    
    # Check dependencies
    if not check_dependencies():
        print("\n❌ Please install missing dependencies before continuing.")
        return
    
    show_capabilities()

    if demonstrate_system():
        print("\n✅ Local demo path succeeded.")
        print("=" * 50)
        print("This repository includes:")
        print("✅ Privacy-preserving pose pipeline helpers")
        print("✅ Healthcare-oriented evaluation utilities")
        print("✅ Failure-case investigation helpers")
        print("✅ Live inference and Streamlit dashboard entry points")
        print("\nResearch/demo software. Not a clinical product.")
    else:
        print("\n❌ System demonstration failed. Please check the setup.")

    show_usage_instructions()

    print("\n" + "=" * 80)
    print("🏥 PRIVACY-PRESERVING FALL DETECTION SYSTEM")
    print("=" * 80)

if __name__ == "__main__":
    main() 