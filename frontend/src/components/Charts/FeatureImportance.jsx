import React, { useEffect, useState } from 'react'
import Plot from 'react-plotly.js'

function useIsNarrow(breakpoint = 540) {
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
  if (s.length <= maxLen) return s
  const head = Math.max(4, Math.floor((maxLen - 1) * 0.45))
  const tail = Math.max(4, maxLen - 1 - head)
  return `${s.slice(0, head)}…${s.slice(-tail)}`
}

export default function FeatureImportance({ features = [], title = 'Important features', method = '' }) {
  const isNarrow = useIsNarrow(540)
  if (!features.length) return <div className="empty-state"><p>No feature importance data available.</p></div>

  const top = [...features]
    .sort((a, b) => Math.abs(b.importance) - Math.abs(a.importance))
    .slice(0, isNarrow ? 8 : 12)
    .reverse()
  const vals = top.map((f) => Math.abs(f.importance))
  const maxVal = Math.max(...vals, 0.001)
  const maxChars = isNarrow ? 15 : 28

  const chartHeight = Math.max(240, 100 + top.length * (isNarrow ? 28 : 26))

  return (
    <Plot
      data={[{
        type: 'bar',
        x: vals,
        y: top.map((f) => f.feature),
        customdata: top.map((f) => f.feature),
        hovertemplate: '%{customdata}<br>Importance: %{x:.4f}<extra></extra>',
        orientation: 'h',
        marker: {
          color: top.map((_, i) => `hsl(355, 72%, ${42 + i * 2.5}%)`),
        },
        text: vals.map((v) => v.toFixed(3)),
        textposition: 'outside',
        constraintext: 'none',
        textfont: { color: '#e5e5e5', size: isNarrow ? 10 : 11 },
      }]}
      layout={{
        title: {
          text: isNarrow ? title : `${title}${method ? ` (${method})` : ''}`,
          font: { size: isNarrow ? 13 : 14, color: '#ffffff' },
          x: 0.02,
          xanchor: 'left',
        },
        xaxis: {
          title: 'Importance',
          range: [0, maxVal * (isNarrow ? 1.32 : 1.24)],
          tickfont: { color: '#b3b3b3', size: isNarrow ? 10 : 11 },
          gridcolor: 'rgba(255,255,255,0.08)',
          zerolinecolor: 'rgba(255,255,255,0.15)',
          automargin: true,
        },
        yaxis: {
          tickmode: 'array',
          tickvals: top.map((f) => f.feature),
          ticktext: top.map((f) => shortLabel(f.feature, maxChars)),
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
