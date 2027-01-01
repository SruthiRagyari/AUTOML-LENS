import React, { useEffect, useState } from 'react'
import Plot from 'react-plotly.js'

function useIsNarrow(breakpoint = 460) {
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
  const isNarrow = useIsNarrow(460)
  if (!matrix.length) return <div className="empty-state"><p>No confusion matrix available.</p></div>
  const displayLabels = formatLabels(labels, matrix.length)
  const plotSize = isNarrow ? 230 : 280

  return (
    <div className="confusion-matrix-wrap">
      <Plot
        key={isNarrow ? 'cm-narrow' : 'cm-wide'}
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
          width: plotSize,
          height: 230,
          xaxis: { title: 'Predicted', tickfont: { color: '#e5e5e5', size: 11 }, side: 'bottom', automargin: true },
          yaxis: { title: 'Actual', autorange: 'reversed', tickfont: { color: '#e5e5e5', size: 11 }, automargin: true },
          margin: { l: 46, r: 10, t: 10, b: 42 },
          paper_bgcolor: 'transparent',
          plot_bgcolor: 'transparent',
          font: { family: 'Inter, Arial, sans-serif', size: 11, color: '#b3b3b3' },
        }}
        style={{ width: `${plotSize}px`, height: '230px', margin: '0 auto', display: 'block' }}
        config={{ displayModeBar: false }}
      />
    </div>
  )
}
