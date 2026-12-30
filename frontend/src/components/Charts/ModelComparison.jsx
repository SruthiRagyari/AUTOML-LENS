import React, { useEffect, useState } from 'react'
import Plot from 'react-plotly.js'

function useContainerWidth(breakpoint = 540) {
  const [narrow, setNarrow] = useState(() =>
    typeof window !== 'undefined' ? window.innerWidth <= breakpoint : false
  )
  useEffect(() => {
    const onResize = () => setNarrow(window.innerWidth <= breakpoint)
    window.addEventListener('resize', onResize)
    return () => window.removeEventListener('resize', onResize)
  }, [breakpoint])
  return narrow
}

function shortLabel(text, maxLen) {
  const s = String(text || '')
  return s.length > maxLen ? `${s.slice(0, maxLen - 1)}…` : s
}

export default function ModelComparison({ models = [], metric = 'Score', winnerName = '' }) {
  const isNarrow = useContainerWidth(540)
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

  const maxChars = isNarrow ? 16 : 28
  const labels = sorted.map((m) => {
    const base = isWinner(m) ? `${m.display_name} *` : m.display_name
    return shortLabel(base, maxChars)
  })
  const hoverNames = sorted.map((m) => (isWinner(m) ? `${m.display_name} (Winner)` : m.display_name))
  const scores = sorted.map((m) => Number(m.score ?? 0))
  const maxScore = Math.max(...scores, 1)

  const chartHeight = Math.max(220, 110 + sorted.length * (isNarrow ? 38 : 42))

  return (
    <Plot
      data={[{
        type: 'bar',
        x: scores,
        y: labels,
        customdata: hoverNames,
        hovertemplate: '%{customdata}<br>' + metric + ': %{x:.4f}<extra></extra>',
        orientation: 'h',
        marker: {
          color: sorted.map((m, i) =>
            (isWinner(m) || (!anyExplicitWinner && i === 0)) ? '#E50914' : '#5f5f5f'
          ),
        },
        text: scores.map((s) => s.toFixed(4)),
        textposition: 'outside',
        constraintext: 'none',
        textfont: { color: '#e5e5e5', size: isNarrow ? 10 : 12 },
      }]}
      layout={{
        title: {
          text: isNarrow ? `${metric} (* Winner)` : `Model Comparison — ${metric} (* Winner)`,
          font: { size: isNarrow ? 13 : 14, color: '#ffffff' },
          x: 0.02,
          xanchor: 'left',
        },
        xaxis: {
          title: metric,
          range: [0, maxScore <= 1 ? Math.min(1.22, maxScore * 1.28) : maxScore * 1.25],
          tickfont: { color: '#b3b3b3', size: isNarrow ? 10 : 11 },
          gridcolor: 'rgba(255,255,255,0.08)',
          zerolinecolor: 'rgba(255,255,255,0.15)',
          automargin: true,
        },
        yaxis: {
          autorange: 'reversed',
          tickfont: { color: '#e5e5e5', size: isNarrow ? 10 : 11 },
          automargin: true,
        },
        margin: { l: isNarrow ? 6 : 12, r: isNarrow ? 14 : 24, t: 40, b: 40 },
        paper_bgcolor: 'transparent',
        plot_bgcolor: 'transparent',
        font: { family: 'Inter, Arial, sans-serif', size: isNarrow ? 11 : 12, color: '#b3b3b3' },
        height: chartHeight,
        autosize: true,
      }}
      useResizeHandler
      style={{ width: '100%', height: `${chartHeight}px`, display: 'block' }}
      config={{ displayModeBar: false, responsive: true }}
    />
  )
}
