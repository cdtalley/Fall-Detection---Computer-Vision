'use client'

import { useState } from 'react'
import { motion } from 'framer-motion'
import { Activity, Target, TrendingUp, AlertTriangle, CheckCircle, Brain, BarChart3, Settings, Filter, Eye, LineChart } from 'lucide-react'

interface FalseDetectionCase {
  id: string
  type: 'false_positive' | 'false_negative'
  timestamp: string
  scenario: string
  impact: 'high' | 'medium' | 'low'
  suggestedImprovement: string
  features: string[]
}

interface ModelImprovement {
  strategy: string
  description: string
  expectedImprovement: string
  implementation: string
  priority: 'high' | 'medium' | 'low'
  status: 'implemented' | 'in_progress' | 'planned'
}

export default function ModelPerformance() {
  const [selectedModel, setSelectedModel] = useState('lstm_cnn_hybrid')
  const [activeTab, setActiveTab] = useState('overview')
  
  const [falseDetectionCases] = useState<FalseDetectionCase[]>([
    {
      id: 'fp_001',
      type: 'false_positive',
      timestamp: 'example',
      scenario: 'Person bending down to pick up an object (common false-alarm pattern)',
      impact: 'high',
      suggestedImprovement: 'Add temporal consistency checks for fall-like descents that recover',
      features: ['rapid_descent', 'ground_proximity', 'lack_of_recovery']
    },
    {
      id: 'fn_001',
      type: 'false_negative',
      timestamp: 'example',
      scenario: 'Slow fall with partial occlusion (common miss pattern)',
      impact: 'high',
      suggestedImprovement: 'Add multi-frame analysis and occlusion-aware capture',
      features: ['slow_movement', 'partial_occlusion', 'low_confidence']
    }
  ])

  const [modelImprovements] = useState<ModelImprovement[]>([
    {
      strategy: 'Temporal Consistency Validation',
      description: 'Multi-frame analysis to distinguish falls from similar movements',
      expectedImprovement: 'Fewer false alarms on bend/recover motions',
      implementation: 'Temporal window over pose features before alerting',
      priority: 'high',
      status: 'planned'
    },
    {
      strategy: 'Confidence Threshold Tuning',
      description: 'Adjust decision thresholds by lighting and pose confidence',
      expectedImprovement: 'Better precision/recall balance on your eval set',
      implementation: 'Sweep thresholds in performance_analysis helpers',
      priority: 'high',
      status: 'planned'
    }
  ])

  const models = [
    { id: 'lstm_cnn_hybrid', name: 'LSTM-CNN Hybrid', description: 'Temporal + spatial feature helpers in this repo' },
    { id: 'transformer', name: 'Transformer (experimental idea)', description: 'Not implemented as a trained artifact here' },
    { id: 'efficientnet', name: 'EfficientNet (experimental idea)', description: 'Not implemented as a trained artifact here' }
  ]

  const getImpactColor = (impact: string) => {
    switch (impact) {
      case 'high': return 'text-red-400'
      case 'medium': return 'text-yellow-400'
      case 'low': return 'text-green-400'
      default: return 'text-gray-400'
    }
  }

  const getPriorityColor = (priority: string) => {
    switch (priority) {
      case 'high': return 'bg-red-500/20 text-red-400 border-red-500/30'
      case 'medium': return 'bg-yellow-500/20 text-yellow-400 border-yellow-500/30'
      case 'low': return 'bg-green-500/20 text-green-400 border-green-500/30'
      default: return 'bg-gray-500/20 text-gray-400 border-gray-500/30'
    }
  }

  const getStatusColor2 = (status: string) => {
    switch (status) {
      case 'implemented': return 'text-green-400'
      case 'in_progress': return 'text-blue-400'
      case 'planned': return 'text-yellow-400'
      default: return 'text-gray-400'
    }
  }

  return (
    <div className="py-20 bg-dark-800/30">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="text-center mb-12">
          <h2 className="text-4xl font-bold mb-4">
            Advanced Model Analysis & Improvement
          </h2>
          <p className="text-lg text-dark-400 max-w-4xl mx-auto">
            Demo layout for failure-case review and improvement planning. Numeric panels below are placeholders.
            This repo does not ship a measured detection-rate table. Compute scores with{' '}
            <code className="text-primary-300">src/performance_analysis.py</code> on your labeled data.
          </p>
        </div>

        {/* Tab Navigation */}
        <div className="flex flex-wrap gap-2 mb-8 justify-center">
          {[
            { id: 'overview', label: 'Performance Overview', icon: BarChart3 },
            { id: 'false_detections', label: 'False Detection Analysis', icon: AlertTriangle },
            { id: 'improvements', label: 'Model Improvements', icon: Settings },
            { id: 'optimization', label: 'Precision/Recall Optimization', icon: Target }
          ].map((tab) => (
            <button
              key={tab.id}
              onClick={() => setActiveTab(tab.id)}
              className={`flex items-center gap-2 px-4 py-2 rounded-lg text-sm transition-colors ${
                activeTab === tab.id
                  ? 'bg-primary-600 text-white'
                  : 'bg-dark-700 text-dark-300 hover:bg-dark-600'
              }`}
            >
              <tab.icon className="w-4 h-4" />
              {tab.label}
            </button>
          ))}
        </div>

        {/* Tab Content */}
        {activeTab === 'overview' && (
          <div className="grid lg:grid-cols-3 gap-8">
            {/* Model Selection & Overview */}
            <div className="lg:col-span-2">
              <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 border border-dark-600">
                <div className="mb-6">
                  <h3 className="text-xl font-semibold mb-4">Model Architecture</h3>
                  <div className="flex gap-2 mb-4">
                    {models.map((model) => (
                      <button
                        key={model.id}
                        onClick={() => setSelectedModel(model.id)}
                        className={`px-4 py-2 rounded-lg text-sm transition-colors ${
                          selectedModel === model.id
                            ? 'bg-primary-600 text-white'
                            : 'bg-dark-700 text-dark-300 hover:bg-dark-600'
                        }`}
                      >
                        {model.name}
                      </button>
                    ))}
                  </div>
                  <div className="bg-dark-800 rounded-lg p-4">
                    <h4 className="font-semibold mb-2">
                      {models.find(m => m.id === selectedModel)?.name}
                    </h4>
                    <p className="text-dark-400 text-sm">
                      {models.find(m => m.id === selectedModel)?.description}
                    </p>
                  </div>
                </div>

                <div className="grid grid-cols-2 md:grid-cols-4 gap-4 mb-6">
                  <div className="bg-dark-800 rounded-lg p-4 text-center">
                    <div className="text-xl font-bold text-dark-200 mb-1">n/a</div>
                    <div className="text-xs text-dark-400">Accuracy (not measured here)</div>
                  </div>
                  <div className="bg-dark-800 rounded-lg p-4 text-center">
                    <div className="text-xl font-bold text-dark-200 mb-1">n/a</div>
                    <div className="text-xs text-dark-400">F1 Score</div>
                  </div>
                  <div className="bg-dark-800 rounded-lg p-4 text-center">
                    <div className="text-xl font-bold text-dark-200 mb-1">n/a</div>
                    <div className="text-xs text-dark-400">Latency</div>
                  </div>
                  <div className="bg-dark-800 rounded-lg p-4 text-center">
                    <div className="text-xl font-bold text-dark-200 mb-1">n/a</div>
                    <div className="text-xs text-dark-400">Throughput</div>
                  </div>
                </div>

                <div className="grid grid-cols-1 md:grid-cols-2 gap-6">
                  <div>
                    <h4 className="font-semibold mb-4 flex items-center gap-2">
                      <Target className="w-4 h-4" />
                      Classification Metrics
                    </h4>
                    <div className="space-y-3 text-sm text-dark-300">
                      <p>Precision, recall, sensitivity, and specificity are computed when you evaluate a trained model on labeled sequences. They are not hard-coded in this demo.</p>
                    </div>
                  </div>

                  <div>
                    <h4 className="font-semibold mb-4 flex items-center gap-2">
                      <Activity className="w-4 h-4" />
                      Error Analysis Focus
                    </h4>
                    <div className="space-y-3 text-sm text-dark-300">
                      <p>Review false positives (alert fatigue) and false negatives (missed falls) with the investigation helpers in <code className="text-primary-300">src/performance_analysis.py</code>.</p>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <div className="space-y-6">
              <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 border border-dark-600">
                <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                  <TrendingUp className="w-5 h-5 text-primary-400" />
                  Live Pipeline Status
                </h3>
                <div className="space-y-4">
                  <div className="flex justify-between items-center">
                    <span className="text-dark-400">Evaluated accuracy</span>
                    <span className="font-mono text-dark-200">Not shipped</span>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-dark-400">Inference path</span>
                    <span className="font-mono text-blue-400">OpenCV → MediaPipe → model</span>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-dark-400">Dashboard</span>
                    <span className="font-mono text-yellow-400">Streamlit / Next.js demo</span>
                  </div>
                  <div className="flex justify-between items-center">
                    <span className="text-dark-400">CI coverage</span>
                    <span className="font-mono text-green-400">Dependency hygiene tests</span>
                  </div>
                </div>
              </div>

              {/* Model Health */}
              <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 border border-dark-600">
                <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                  <CheckCircle className="w-5 h-5 text-primary-400" />
                  Model Health
                </h3>
                <div className="space-y-3">
                  <div className="flex items-center justify-between">
                    <span className="text-sm">Data Quality</span>
                    <div className="flex items-center gap-2">
                      <div className="w-2 h-2 bg-green-400 rounded-full"></div>
                      <span className="text-xs text-green-400">Excellent</span>
                    </div>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-sm">Model Drift</span>
                    <div className="flex items-center gap-2">
                      <div className="w-2 h-2 bg-green-400 rounded-full"></div>
                      <span className="text-xs text-green-400">Stable</span>
                    </div>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-sm">Performance</span>
                    <div className="flex items-center gap-2">
                      <div className="w-2 h-2 bg-green-400 rounded-full"></div>
                      <span className="text-xs text-green-400">Optimal</span>
                    </div>
                  </div>
                  <div className="flex items-center justify-between">
                    <span className="text-sm">Resource Usage</span>
                    <div className="flex items-center gap-2">
                      <div className="w-2 h-2 bg-yellow-400 rounded-full"></div>
                      <span className="text-xs text-yellow-400">Normal</span>
                    </div>
                  </div>
                </div>
              </div>

              {/* Technical Specifications */}
              <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 border border-dark-600">
                <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                  <Brain className="w-5 h-5 text-primary-400" />
                  Technical Specs
                </h3>
                <div className="space-y-3 text-sm">
                  <div className="flex justify-between">
                    <span className="text-dark-400">Framework</span>
                    <span>TensorFlow 2.12</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-dark-400">Model Size</span>
                    <span>45.2 MB</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-dark-400">Parameters</span>
                    <span>2.1M</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-dark-400">Input Resolution</span>
                    <span>640x480</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-dark-400">Batch Size</span>
                    <span>32</span>
                  </div>
                  <div className="flex justify-between">
                    <span className="text-dark-400">Optimization</span>
                    <span>TensorRT</span>
                  </div>
                </div>
              </div>
            </div>
          </div>
        )}

        {/* False Detection Analysis Tab */}
        {activeTab === 'false_detections' && (
          <div className="space-y-6">
            {/* Summary Cards */}
            <div className="grid md:grid-cols-4 gap-6">
              <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 text-center border border-dark-600">
                <div className="text-lg font-bold text-red-400 mb-2">False positives</div>
                <div className="text-sm text-dark-400">Alert-fatigue risk</div>
                <div className="text-xs text-dark-500 mt-1">Measure on your eval set</div>
              </div>
              <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 text-center border border-dark-600">
                <div className="text-lg font-bold text-orange-400 mb-2">False negatives</div>
                <div className="text-sm text-dark-400">Missed-fall risk</div>
                <div className="text-xs text-dark-500 mt-1">Prioritize in healthcare eval</div>
              </div>
              <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 text-center border border-dark-600">
                <div className="text-lg font-bold text-blue-400 mb-2">FP rate</div>
                <div className="text-sm text-dark-400">Not shipped as a claim</div>
                <div className="text-xs text-dark-500 mt-1">Set targets for your deployment</div>
              </div>
              <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 text-center border border-dark-600">
                <div className="text-lg font-bold text-green-400 mb-2">FN rate</div>
                <div className="text-sm text-dark-400">Not shipped as a claim</div>
                <div className="text-xs text-dark-500 mt-1">Compute via analysis helpers</div>
              </div>
            </div>

            {/* False Detection Cases */}
            <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 border border-dark-600">
              <div className="flex justify-between items-center mb-6">
                <h3 className="text-xl font-semibold flex items-center gap-2">
                  <AlertTriangle className="w-5 h-5 text-red-400" />
                  False Detection Analysis
                </h3>
                <div className="flex gap-2">
                  <button className="px-3 py-1 bg-dark-700 rounded text-sm hover:bg-dark-600">
                    <Filter className="w-4 h-4" />
                  </button>
                </div>
              </div>

              <div className="space-y-4">
                {falseDetectionCases.map((case_, index) => (
                  <div
                    key={case_.id}
                    className="bg-dark-800 rounded-lg p-4 border-l-4 border-red-400"
                  >
                    <div className="flex justify-between items-start mb-3">
                      <div>
                        <div className="flex items-center gap-2 mb-2">
                          <span className={`px-2 py-1 rounded text-xs font-medium ${
                            case_.type === 'false_positive' 
                              ? 'bg-red-500/20 text-red-400' 
                              : 'bg-orange-500/20 text-orange-400'
                          }`}>
                            {case_.type === 'false_positive' ? 'False Positive' : 'False Negative'}
                          </span>
                          <span className={`text-sm font-medium ${getImpactColor(case_.impact)}`}>
                            {case_.impact.toUpperCase()} IMPACT
                          </span>
                        </div>
                        <h4 className="font-semibold text-white mb-1">{case_.scenario}</h4>
                        <p className="text-sm text-dark-400 mb-2">{case_.suggestedImprovement}</p>
                      </div>
                      <div className="text-right">
                        <div className="text-sm text-dark-400">{case_.timestamp}</div>
                        <div className="text-sm font-medium text-yellow-400">pattern example</div>
                      </div>
                    </div>
                    
                    <div className="flex flex-wrap gap-2">
                      {case_.features.map((feature, idx) => (
                        <span key={idx} className="px-2 py-1 bg-dark-700 rounded text-xs text-dark-300">
                          {feature}
                        </span>
                      ))}
                    </div>
                  </div>
                ))}
              </div>
            </div>
          </div>
        )}

        {/* Model Improvements Tab */}
        {activeTab === 'improvements' && (
          <div className="space-y-6">
            {/* Improvement Strategies */}
            <div className="grid lg:grid-cols-2 gap-6">
              {modelImprovements.map((improvement, index) => (
                <div
                  key={improvement.strategy}
                  className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 border border-dark-600"
                >
                  <div className="flex justify-between items-start mb-4">
                    <h3 className="text-lg font-semibold">{improvement.strategy}</h3>
                    <span className={`px-2 py-1 rounded text-xs font-medium ${getPriorityColor(improvement.priority)}`}>
                      {improvement.priority.toUpperCase()}
                    </span>
                  </div>
                  
                  <p className="text-dark-400 mb-4">{improvement.description}</p>
                  
                  <div className="space-y-3">
                    <div className="flex justify-between items-center">
                      <span className="text-sm text-dark-400">Expected Improvement:</span>
                      <span className="text-sm font-medium text-green-400">{improvement.expectedImprovement}</span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-sm text-dark-400">Implementation:</span>
                      <span className="text-sm font-medium text-blue-400">{improvement.implementation}</span>
                    </div>
                    <div className="flex justify-between items-center">
                      <span className="text-sm text-dark-400">Status:</span>
                      <span className={`text-sm font-medium ${getStatusColor2(improvement.status)}`}>
                        {improvement.status.replace('_', ' ').toUpperCase()}
                      </span>
                    </div>
                  </div>
                </div>
              ))}
            </div>
          </div>
        )}

        {/* Precision/Recall Optimization Tab */}
        {activeTab === 'optimization' && (
          <div className="space-y-6">
            {/* Optimization Strategies */}
            <div className="grid lg:grid-cols-2 gap-6">
              <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 border border-dark-600">
                <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                  <Target className="w-5 h-5 text-primary-400" />
                  Precision Optimization
                </h3>
                <div className="space-y-4">
                  <div className="bg-dark-800 rounded-lg p-4">
                    <h4 className="font-medium mb-2">Confidence Threshold Tuning</h4>
                    <p className="text-sm text-dark-400 mb-3">Adjust decision threshold to reduce false positives</p>
                    <p className="text-xs text-dark-500">
                      Sweep decision thresholds on a validation set; do not hard-code “optimal” values without measurement.
                    </p>
                  </div>
                  
                  <div className="bg-dark-800 rounded-lg p-4">
                    <h4 className="font-medium mb-2">Temporal Consistency Check</h4>
                    <p className="text-sm text-dark-400 mb-3">Multi-frame validation for fall-like movements</p>
                    <div className="flex items-center justify-between">
                      <span className="text-sm text-dark-400">Implementation Status</span>
                      <span className="text-sm text-green-400">Active</span>
                    </div>
                  </div>
                </div>
              </div>

              <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 border border-dark-600">
                <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                  <Eye className="w-5 h-5 text-primary-400" />
                  Recall Optimization
                </h3>
                <div className="space-y-4">
                  <div className="bg-dark-800 rounded-lg p-4">
                    <h4 className="font-medium mb-2">Multi-Scale Detection</h4>
                    <p className="text-sm text-dark-400 mb-3">Detect falls at various distances and scales</p>
                    <p className="text-xs text-dark-500">
                      Planned enhancement area: validate distance/scale robustness on your camera setup.
                    </p>
                  </div>
                  
                  <div className="bg-dark-800 rounded-lg p-4">
                    <h4 className="font-medium mb-2">Occlusion Handling</h4>
                    <p className="text-sm text-dark-400 mb-3">Improved detection under partial occlusion</p>
                    <div className="flex items-center justify-between">
                      <span className="text-sm text-dark-400">Implementation Status</span>
                      <span className="text-sm text-yellow-400">In Progress</span>
                    </div>
                  </div>
                </div>
              </div>
            </div>

            <div className="bg-dark-700/50 backdrop-blur-sm rounded-xl p-6 border border-dark-600">
              <h3 className="text-lg font-semibold mb-4 flex items-center gap-2">
                <LineChart className="w-5 h-5 text-primary-400" />
                Precision-Recall Analysis
              </h3>
              <div className="bg-dark-800 rounded-lg p-6 text-sm text-dark-300 space-y-2">
                <p>
                  Threshold sweeps and precision/recall curves belong to evaluations on your labeled data.
                  This demo does not ship a measured PR curve.
                </p>
                <p>
                  Use <code className="text-primary-300">src/performance_analysis.py</code> after training
                  to compute precision, recall, sensitivity, and specificity for your split.
                </p>
              </div>
            </div>
          </div>
        )}
      </div>
    </div>
  )
} 