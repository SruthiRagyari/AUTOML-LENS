import React from 'react'
import Plot from 'react-plotly.js'

export default function FeatureImportance({ features = [], title = 'Important features', method = '' }) {
  if (!features.length) return <div className="empty-state"><p>No feature importance data available.</p></div>
  const top = [...features]
    .sort((a, b) => Math.abs(b.importance) - Math.abs(a.importance))
    .slice(0, 12)
    .reverse()
  return (
    <Plot
      data={[{
        type: 'bar',
        x: top.map((f) => Math.abs(f.importance)),
        y: top.map((f) => f.feature),
        orientation: 'h',
        marker: {
          color: top.map((_, i) => `hsl(355, 72%, ${42 + i * 2.5}%)`),
        },
        text: top.map((f) => Math.abs(f.importance).toFixed(4)),
        textposition: 'auto',
        textfont: { color: '#ffffff', size: 11 },
      }]}
      layout={{
        title: { text: `${title}${method ? ` (${method})` : ''}`, font: { size: 14, color: '#ffffff' } },
        xaxis: {
          title: 'Importance',
          tickfont: { color: '#b3b3b3', size: 11 },
          gridcolor: 'rgba(255,255,255,0.08)',
          zerolinecolor: 'rgba(255,255,255,0.15)',
          automargin: true,
        },
        yaxis: {
          tickfont: { color: '#e5e5e5', size: 11 },
          automargin: true,
        },
        margin: { l: 12, r: 24, t: 44, b: 44 },
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: { family: 'Inter, Arial, sans-serif', size: 12, color: '#b3b3b3' },
        height: Math.max(260, 120 + top.length * 28),
        autosize: true,
      }}
      useResizeHandler
      style={{ width: '100%', maxWidth: '100%' }}
      config={{ displayModeBar: false, responsive: true }}
    />
  )
}
