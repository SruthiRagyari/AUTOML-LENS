import React from 'react'
import Plot from 'react-plotly.js'

export default function ModelComparison({ models = [], metric = 'Score', winnerName = '' }) {
  if (!models.length) return <div className="empty-state"><p>No models to compare yet.</p></div>

  const lowerBetter = ['rmse', 'mae', 'mse', 'mape'].includes(String(metric || '').toLowerCase())
  const sorted = [...models].sort((a, b) =>
    lowerBetter ? (a.score ?? 0) - (b.score ?? 0) : (b.score ?? 0) - (a.score ?? 0)
  )

  const norm = (s) => String(s || '').trim().toLowerCase()
  const targetWinner = norm(winnerName)
  const isWinner = (m) => {
    if (m.is_best) return true
    if (!targetWinner) return false
    return norm(m.display_name) === targetWinner || norm(m.model_name) === targetWinner
  }
  const anyExplicitWinner = sorted.some(isWinner)

  return (
    <Plot
      data={[{
        type: 'bar',
        x: sorted.map((m) => Number(m.score ?? 0)),
        y: sorted.map((m) => (isWinner(m) ? `${m.display_name} (Winner)` : m.display_name)),
        orientation: 'h',
        marker: {
          color: sorted.map((m, i) =>
            (isWinner(m) || (!anyExplicitWinner && i === 0)) ? '#E50914' : '#5f5f5f'
          ),
        },
        text: sorted.map((m) => (m.score ?? 0).toFixed(4)),
        textposition: 'auto',
        textfont: { color: '#ffffff', size: 12 },
      }]}
      layout={{
        title: { text: `Model Comparison — ${metric}`, font: { size: 14, color: '#ffffff' } },
        xaxis: {
          title: metric,
          tickfont: { color: '#b3b3b3', size: 11 },
          gridcolor: 'rgba(255,255,255,0.08)',
          zerolinecolor: 'rgba(255,255,255,0.15)',
          automargin: true,
        },
        yaxis: {
          autorange: 'reversed',
          tickfont: { color: '#e5e5e5', size: 11 },
          automargin: true,
        },
        margin: { l: 12, r: 24, t: 44, b: 44 },
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: { family: 'Inter, Arial, sans-serif', size: 12, color: '#b3b3b3' },
        height: Math.max(240, 140 + sorted.length * 42),
        autosize: true,
      }}
      useResizeHandler
      style={{ width: '100%', maxWidth: '100%' }}
      config={{ displayModeBar: false, responsive: true }}
    />
  )
}
