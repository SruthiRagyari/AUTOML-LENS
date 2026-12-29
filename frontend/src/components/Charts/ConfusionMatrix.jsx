import React from 'react'
import Plot from 'react-plotly.js'

function formatLabels(rawLabels, size) {
  if (rawLabels.length === size) {
    const normalized = rawLabels.map((l) => String(l).trim().toLowerCase())
    if (size === 2 && normalized[0] === '0' && normalized[1] === '1') {
      return ['No', 'Yes']
    }
    return rawLabels.map((l) => String(l))
  }
  if (size === 2) return ['No', 'Yes']
  return Array.from({ length: size }, (_, i) => `Class ${i}`)
}

export default function ConfusionMatrix({ matrix = [], labels = [] }) {
  if (!matrix.length) return <div className="empty-state"><p>No confusion matrix available.</p></div>
  const displayLabels = formatLabels(labels, matrix.length)

  return (
    <div className="confusion-matrix-wrap">
      <Plot
        data={[{
          z: matrix,
          x: displayLabels,
          y: displayLabels,
          type: 'heatmap',
          colorscale: [[0, '#1f2937'], [1, '#E50914']],
          text: matrix.map((row) => row.map((v) => String(v))),
          texttemplate: '%{text}',
          textfont: { color: '#ffffff', size: 15 },
          showscale: false,
        }]}
        layout={{
          xaxis: { title: 'Predicted', tickfont: { color: '#e5e5e5', size: 12 }, side: 'bottom', automargin: true },
          yaxis: { title: 'Actual', autorange: 'reversed', tickfont: { color: '#e5e5e5', size: 12 }, automargin: true },
          margin: { l: 56, r: 20, t: 16, b: 48 },
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          font: { family: 'Inter, Arial, sans-serif', size: 12, color: '#b3b3b3' },
          height: 260,
          autosize: true,
        }}
        useResizeHandler
        style={{ width: '100%', maxWidth: '340px' }}
        config={{ displayModeBar: false, responsive: true }}
      />
    </div>
  )
}
