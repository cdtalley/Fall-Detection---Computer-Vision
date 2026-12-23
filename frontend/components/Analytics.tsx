'use client'

import { motion } from 'framer-motion'
import { TrendingUp, CheckCircle, AlertTriangle, Clock, Shield, Activity } from 'lucide-react'
import {
  Chart as ChartJS,
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  ArcElement,
  Title,
  Tooltip,
  Legend,
  Filler,
} from 'chart.js'
import { Line, Bar } from 'react-chartjs-2'

ChartJS.register(
  CategoryScale,
  LinearScale,
  PointElement,
  LineElement,
  BarElement,
  ArcElement,
  Title,
  Tooltip,
  Legend,
  Filler
)

export default function Analytics() {
  // Placeholder series for layout/demo only — not measured evaluation results.
  const accuracyData = {
    labels: ['Week 1', 'Week 2', 'Week 3', 'Week 4', 'Week 5', 'Week 6'],
    datasets: [
      {
        label: 'Sample series (UI demo)',
        data: [0.72, 0.74, 0.73, 0.76, 0.75, 0.77],
        borderColor: 'rgb(34, 197, 94)',
        backgroundColor: 'rgba(34, 197, 94, 0.1)',
        fill: true,
        tension: 0.4,
      },
    ],
  }

  const responseTimeData = {
    labels: ['Mon', 'Tue', 'Wed', 'Thu', 'Fri', 'Sat', 'Sun'],
    datasets: [
      {
        label: 'Sample latency (ms, UI demo)',
        data: [320, 280, 250, 300, 240, 220, 260],
        backgroundColor: 'rgba(59, 130, 246, 0.8)',
        borderColor: 'rgb(59, 130, 246)',
        borderWidth: 2,
      },
    ],
  }

  const chartOptions = {
    responsive: true,
    maintainAspectRatio: false,
    plugins: {
      legend: {
        labels: {
          color: '#f8fafc',
        },
      },
    },
    scales: {
      x: {
        ticks: {
          color: '#94a3b8',
        },
        grid: {
          color: 'rgba(148, 163, 184, 0.1)',
        },
      },
      y: {
        ticks: {
          color: '#94a3b8',
        },
        grid: {
          color: 'rgba(148, 163, 184, 0.1)',
        },
      },
    },
  }

  const focusAreas = [
    {
      label: 'Sensitivity priority',
      value: 'Design goal',
      description: 'Prefer catching falls over minimizing every false alarm',
    },
    {
      label: 'Alert filtering',
      value: 'Design goal',
      description: 'Cooldown and triage helpers to limit alert fatigue',
    },
    {
      label: 'Latency path',
      value: 'Live pipeline',
      description: 'OpenCV capture → pose → classify → dashboard',
    },
    {
      label: 'Privacy mode',
      value: 'Pose-only',
      description: 'Skeleton keypoints; no facial recognition path',
    },
  ]

  const alertHistory = [
    { time: 'Demo', type: 'Normal Activity', detail: 'UI sample', status: 'normal' },
    { time: 'Demo', type: 'High Risk Movement', detail: 'UI sample', status: 'risk' },
    { time: 'Demo', type: 'Normal Activity', detail: 'UI sample', status: 'normal' },
    { time: 'Demo', type: 'Fall Detected', detail: 'UI sample', status: 'fall' },
  ]

  return (
    <section id="analytics" className="py-20 bg-dark-900">
      <div className="max-w-7xl mx-auto px-4 sm:px-6 lg:px-8">
        <div className="section-header">
          <motion.h2
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6 }}
            viewport={{ once: true }}
          >
            Monitoring Dashboard Layout
          </motion.h2>
          <motion.p
            initial={{ opacity: 0, y: 20 }}
            whileInView={{ opacity: 1, y: 0 }}
            transition={{ duration: 0.6, delay: 0.1 }}
            viewport={{ once: true }}
          >
            Illustrative charts and panels for the demo UI. They are not evaluated
            detection-rate results from this repository—run{' '}
            <code className="text-primary-300">src/performance_analysis.py</code> on your labeled data for real metrics.
          </motion.p>
        </div>

        <div className="grid lg:grid-cols-2 gap-8">
          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            whileInView={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.6 }}
            viewport={{ once: true }}
            className="card p-6"
          >
            <div className="flex items-center justify-between mb-6">
              <h3 className="text-lg font-semibold flex items-center">
                <TrendingUp className="w-5 h-5 mr-2 text-primary-400" />
                Sample Score Series
              </h3>
            </div>
            <div className="chart-container">
              <Line data={accuracyData} options={chartOptions} />
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            whileInView={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.6, delay: 0.1 }}
            viewport={{ once: true }}
            className="card p-6"
          >
            <div className="flex items-center justify-between mb-6">
              <h3 className="text-lg font-semibold flex items-center">
                <Clock className="w-5 h-5 mr-2 text-primary-400" />
                Sample Latency Series
              </h3>
            </div>
            <div className="chart-container">
              <Bar data={responseTimeData} options={chartOptions} />
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            whileInView={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.6, delay: 0.2 }}
            viewport={{ once: true }}
            className="card p-6"
          >
            <div className="flex items-center justify-between mb-6">
              <h3 className="text-lg font-semibold flex items-center">
                <Shield className="w-5 h-5 mr-2 text-primary-400" />
                Monitoring Focus
              </h3>
            </div>
            <div className="compliance-grid">
              {focusAreas.map((item, index) => (
                <motion.div
                  key={item.label}
                  initial={{ opacity: 0, x: 20 }}
                  whileInView={{ opacity: 1, x: 0 }}
                  transition={{ duration: 0.4, delay: index * 0.1 }}
                  viewport={{ once: true }}
                  className="compliance-item"
                >
                  <div className="compliance-icon success">
                    <CheckCircle className="w-4 h-4" />
                  </div>
                  <div className="compliance-content">
                    <div className="compliance-label">{item.label}</div>
                    <div className="compliance-value">{item.value}</div>
                    <div className="text-xs text-dark-400 mt-1">{item.description}</div>
                  </div>
                </motion.div>
              ))}
            </div>
          </motion.div>

          <motion.div
            initial={{ opacity: 0, scale: 0.95 }}
            whileInView={{ opacity: 1, scale: 1 }}
            transition={{ duration: 0.6, delay: 0.3 }}
            viewport={{ once: true }}
            className="card p-6"
          >
            <div className="flex items-center justify-between mb-6">
              <h3 className="text-lg font-semibold flex items-center">
                <AlertTriangle className="w-5 h-5 mr-2 text-primary-400" />
                Alert History (UI sample)
              </h3>
            </div>
            <div className="alert-history">
              {alertHistory.map((alert, index) => (
                <motion.div
                  key={index}
                  initial={{ opacity: 0, y: 10 }}
                  whileInView={{ opacity: 1, y: 0 }}
                  transition={{ duration: 0.3, delay: index * 0.1 }}
                  viewport={{ once: true }}
                  className={`alert-item ${alert.status}`}
                >
                  <div className="alert-time">{alert.time}</div>
                  <div className="alert-type">{alert.type}</div>
                  <div className="alert-confidence">{alert.detail}</div>
                </motion.div>
              ))}
            </div>
          </motion.div>
        </div>

        <motion.div
          initial={{ opacity: 0, y: 20 }}
          whileInView={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.6, delay: 0.4 }}
          viewport={{ once: true }}
          className="mt-12 grid md:grid-cols-4 gap-6"
        >
          <div className="card p-6 text-center">
            <Activity className="w-8 h-8 text-primary-400 mx-auto mb-2" />
            <div className="text-lg font-semibold mb-1">Pose keypoints</div>
            <div className="text-sm text-dark-400">Anonymous skeleton view</div>
          </div>
          <div className="card p-6 text-center">
            <Clock className="w-8 h-8 text-primary-400 mx-auto mb-2" />
            <div className="text-lg font-semibold mb-1">Live path</div>
            <div className="text-sm text-dark-400">Capture → model → alert UI</div>
          </div>
          <div className="card p-6 text-center">
            <TrendingUp className="w-8 h-8 text-primary-400 mx-auto mb-2" />
            <div className="text-lg font-semibold mb-1">Eval tooling</div>
            <div className="text-sm text-dark-400">Compute metrics on your data</div>
          </div>
          <div className="card p-6 text-center">
            <Shield className="w-8 h-8 text-primary-400 mx-auto mb-2" />
            <div className="text-lg font-semibold mb-1">No face path</div>
            <div className="text-sm text-dark-400">Movement patterns only</div>
          </div>
        </motion.div>
      </div>
    </section>
  )
}
