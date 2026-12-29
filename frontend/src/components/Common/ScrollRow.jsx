import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { FiChevronLeft, FiChevronRight } from 'react-icons/fi'
import '../../styles/browse.css'

const COVER_PALETTES = [
  { c1: '#5c1419', c2: '#1a0a0c', line: 'rgba(255,255,255,0.14)', pattern: 'diagonal' },
  { c1: '#15324a', c2: '#09141f', line: 'rgba(130,190,255,0.18)', pattern: 'arcs' },
  { c1: '#134232', c2: '#081a14', line: 'rgba(110,235,180,0.16)', pattern: 'dots' },
  { c1: '#593610', c2: '#1d1206', line: 'rgba(255,205,120,0.18)', pattern: 'grid' },
  { c1: '#3b1e54', c2: '#140b1d', line: 'rgba(210,165,255,0.16)', pattern: 'stripes' },
  { c1: '#14444a', c2: '#081b1e', line: 'rgba(110,225,235,0.16)', pattern: 'diamonds' },
  { c1: '#522218', c2: '#1b0b08', line: 'rgba(255,155,125,0.16)', pattern: 'scan' },
  { c1: '#2d333d', c2: '#111419', line: 'rgba(200,210,225,0.16)', pattern: 'bars' },
]

const METRIC_SHORT = {
  f1_weighted: 'F1',
  f1_macro: 'F1',
  f1: 'F1',
  accuracy: 'Acc',
  balanced_accuracy: 'Bal Acc',
  roc_auc: 'AUC',
  pr_auc: 'PR-AUC',
  precision_weighted: 'Prec',
  recall_weighted: 'Rec',
  r2: 'R²',
  neg_root_mean_squared_error: 'RMSE',
  rmse: 'RMSE',
  neg_mean_absolute_error: 'MAE',
  mae: 'MAE',
  neg_mean_squared_error: 'MSE',
  mse: 'MSE',
}

function hashSeed(seed = '') {
  let h = 2166136261
  const text = String(seed).toLowerCase()
  for (let i = 0; i < text.length; i++) {
    h ^= text.charCodeAt(i)
    h = Math.imul(h, 16777619)
  }
  return h >>> 0
}

export function tileGradient(seed = '') {
  const pal = COVER_PALETTES[hashSeed(seed) % COVER_PALETTES.length]
  return `linear-gradient(135deg, ${pal.c1}, ${pal.c2})`
}

export function shortMetricLabel(metric) {
  if (!metric) return ''
  const key = String(metric).toLowerCase()
  return METRIC_SHORT[key] || String(metric).replace(/_/g, ' ').slice(0, 10)
}

export function formatScore(value) {
  if (value === null || value === undefined || value === '') return '—'
  const n = Number(value)
  if (!Number.isFinite(n)) return '—'
  return Math.abs(n) >= 100 ? n.toFixed(0) : Math.abs(n) >= 10 ? n.toFixed(2) : n.toFixed(3)
}

export function formatMetricScore(value, metric) {
  const num = formatScore(value)
  if (num === '—') return '—'
  const label = shortMetricLabel(metric)
  return label ? `${label} ${num}` : num
}

function CoverPattern({ pattern, color, id }) {
  if (pattern === 'diagonal') {
    return (
      <g stroke={color} strokeWidth="2">
        {Array.from({ length: 14 }).map((_, i) => (
          <line key={i} x1={i * 28 - 60} y1="180" x2={i * 28 + 120} y2="0" />
        ))}
      </g>
    )
  }
  if (pattern === 'arcs') {
    return (
      <g fill="none" stroke={color} strokeWidth="2">
        {[55, 95, 135, 175, 215].map((r) => (
          <circle key={r} cx="285" cy="145" r={r} />
        ))}
      </g>
    )
  }
  if (pattern === 'dots') {
    return (
      <g fill={color}>
        {Array.from({ length: 10 }).map((_, x) =>
          Array.from({ length: 6 }).map((__, y) => (
            <circle key={`${x}-${y}`} cx={24 + x * 30} cy={18 + y * 28} r={(x + y) % 2 === 0 ? 3.5 : 2} />
          ))
        )}
      </g>
    )
  }
  if (pattern === 'grid') {
    return (
      <g stroke={color} strokeWidth="1.5">
        {Array.from({ length: 9 }).map((_, x) => (
          <line key={`v-${x}`} x1={x * 40} y1="0" x2={x * 40} y2="180" />
        ))}
        {Array.from({ length: 6 }).map((_, y) => (
          <line key={`h-${y}`} x1="0" y1={y * 36} x2="320" y2={y * 36} />
        ))}
      </g>
    )
  }
  if (pattern === 'stripes') {
    return (
      <g fill={color}>
        {[0, 1, 2, 3, 4].map((i) => (
          <rect key={i} x={190 + i * 24} y="0" width="12" height="180" transform="skewX(-18)" />
        ))}
      </g>
    )
  }
  if (pattern === 'diamonds') {
    return (
      <g fill="none" stroke={color} strokeWidth="1.8">
        {[35, 65, 95, 125].map((s) => (
          <polygon key={s} points={`240,${90 - s} ${240 + s},90 240,${90 + s} ${240 - s},90`} />
        ))}
      </g>
    )
  }
  if (pattern === 'scan') {
    return (
      <g stroke={color} strokeWidth="2">
        {Array.from({ length: 12 }).map((_, i) => (
          <line key={i} x1={120 - (i % 3) * 28} y1={14 + i * 14} x2="320" y2={14 + i * 14} />
        ))}
      </g>
    )
  }
  return (
    <g fill={color}>
      {[34, 58, 86, 62, 108, 76, 128].map((h, i) => (
        <rect key={`${id}-${i}`} x={165 + i * 21} y={180 - h} width="13" height={h} rx="1" />
      ))}
    </g>
  )
}

/** Distinct gradient + geometric pattern 16:9 poster cover with large readable title. */
export function TileArtwork({ seed = '', label = '', tag = '', featured = false }) {
  const h = hashSeed(seed)
  const pal = COVER_PALETTES[h % COVER_PALETTES.length]
  const gradId = `tg-${h}`

  return (
    <>
      <svg
        className="browse-tile-svg"
        viewBox="0 0 320 180"
        preserveAspectRatio="xMidYMid slice"
        aria-hidden="true"
      >
        <defs>
          <linearGradient id={gradId} x1="0" y1="0" x2="1" y2="1">
            <stop offset="0%" stopColor={pal.c1} />
            <stop offset="100%" stopColor={pal.c2} />
          </linearGradient>
        </defs>
        <rect width="320" height="180" fill={`url(#${gradId})`} />
        <CoverPattern pattern={pal.pattern} color={pal.line} id={gradId} />
      </svg>
      {featured && <div className="tile-cover-accent-bar" />}
      <div className="tile-cover-overlay">
        <span className="tile-cover-tag">{tag}</span>
        {label && <h3 className="tile-cover-title">{label}</h3>}
      </div>
    </>
  )
}

/** ExperimentTile used by Landing.jsx and History.jsx */
export function ExperimentTile({ experiment, datasetName, onSelect, featured = false }) {
  const title = experiment.name || datasetName || `Experiment ${experiment.id}`
  const metricText =
    experiment.best_score !== null && experiment.best_score !== undefined
      ? formatMetricScore(experiment.best_score, experiment.primary_metric)
      : String(experiment.status || 'pending').toUpperCase()
  const tag = experiment.problem_type || experiment.status || 'experiment'
  const coverSeed = datasetName || title

  const content = (
    <>
      <div className="browse-tile-media">
        <TileArtwork seed={coverSeed} label={title} tag={tag} featured={featured} />
        <div className="browse-tile-hover-actions">
          <span className="tile-mini-btn primary">Details</span>
          {experiment.status === 'completed' && (
            <Link
              to="/predictions"
              className="tile-mini-btn"
              onClick={(e) => e.stopPropagation()}
            >
              Predict
            </Link>
          )}
        </div>
      </div>
      <div className="browse-tile-footer">
        <p className="browse-tile-title">{datasetName || title}</p>
        <span className="browse-tile-metric">{metricText}</span>
      </div>
    </>
  )

  if (onSelect) {
    return (
      <button type="button" className="browse-tile" onClick={() => onSelect(experiment)}>
        {content}
      </button>
    )
  }

  return (
    <Link to={`/experiment/${experiment.id}`} className="browse-tile">
      {content}
    </Link>
  )
}

/** DatasetTile used by Landing.jsx and History.jsx */
export function DatasetTile({ dataset, onSelect }) {
  const filename = dataset.original_filename || dataset.filename || `Dataset ${dataset.id}`
  const cleanTitle = filename
    .replace(/\.(csv|xlsx|xls)$/i, '')
    .replace(/[_-]+/g, ' ')
    .replace(/sample/i, '')
    .trim() || filename
  const rows = Number.isFinite(Number(dataset.rows))
    ? `${Number(dataset.rows).toLocaleString()} rows`
    : 'Dataset'

  const content = (
    <>
      <div className="browse-tile-media">
        <TileArtwork seed={filename} label={cleanTitle} tag="dataset" />
        <div className="browse-tile-hover-actions">
          <span className="tile-mini-btn primary">Details</span>
          <Link
            to="/datasets"
            className="tile-mini-btn"
            onClick={(e) => e.stopPropagation()}
          >
            Open
          </Link>
        </div>
      </div>
      <div className="browse-tile-footer">
        <p className="browse-tile-title">{filename}</p>
        <span className="browse-tile-metric">{rows}</span>
      </div>
    </>
  )

  if (onSelect) {
    return (
      <button type="button" className="browse-tile" onClick={() => onSelect(dataset)}>
        {content}
      </button>
    )
  }

  return (
    <Link to="/datasets" className="browse-tile">
      {content}
    </Link>
  )
}

export function SkeletonRow({ title = '', count = 5 }) {
  return (
    <section className="browse-row" aria-busy="true">
      <div className="browse-row-header">
        {title ? (
          <h2 className="browse-row-title">{title}</h2>
        ) : (
          <div className="skeleton-block" style={{ width: '160px', height: '24px' }} />
        )}
      </div>
      <div className="browse-track">
        {Array.from({ length: count }).map((_, idx) => (
          <div key={idx} className="skeleton-tile">
            <div className="skeleton-tile-cover" />
            <div className="skeleton-tile-line" />
          </div>
        ))}
      </div>
    </section>
  )
}

export default function ScrollRow({
  title,
  items = [],
  renderItem,
  emptyText = null,
  loading = false,
}) {
  const trackRef = useRef(null)
  const [canPrev, setCanPrev] = useState(false)
  const [canNext, setCanNext] = useState(false)

  const syncArrows = useCallback(() => {
    const el = trackRef.current
    if (!el) return
    const overflow = el.scrollWidth > el.clientWidth + 4
    setCanPrev(overflow && el.scrollLeft > 4)
    setCanNext(overflow && el.scrollLeft + el.clientWidth < el.scrollWidth - 4)
  }, [])

  useEffect(() => {
    const raf = requestAnimationFrame(syncArrows)
    window.addEventListener('resize', syncArrows)

    let observer = null
    if (typeof ResizeObserver !== 'undefined' && trackRef.current) {
      observer = new ResizeObserver(syncArrows)
      observer.observe(trackRef.current)
    }

    return () => {
      cancelAnimationFrame(raf)
      window.removeEventListener('resize', syncArrows)
      observer?.disconnect()
    }
  }, [items.length, loading, syncArrows])

  const scrollByDir = (dir) => {
    const el = trackRef.current
    if (!el) return
    const delta = Math.max(260, Math.round(el.clientWidth * 0.75)) * dir
    el.scrollBy({ left: delta, behavior: 'smooth' })
  }

  if (loading) {
    return <SkeletonRow title={title} />
  }

  if (!items || items.length === 0) {
    if (!emptyText) return null
    return (
      <section className="browse-row">
        <div className="browse-row-header">
          <h2 className="browse-row-title">{title}</h2>
        </div>
        <div className="browse-track" style={{ paddingTop: '12px', paddingBottom: '20px' }}>
          <p style={{ color: '#808080', fontSize: '0.9rem' }}>{emptyText}</p>
        </div>
      </section>
    )
  }

  return (
    <section className="browse-row">
      <div className="browse-row-header">
        <h2 className="browse-row-title">{title}</h2>
      </div>

      <div className="browse-track-wrap">
        {canPrev && (
          <button
            type="button"
            className="browse-arrow left"
            onClick={() => scrollByDir(-1)}
            aria-label={`Scroll ${title} left`}
          >
            <FiChevronLeft />
          </button>
        )}

        <div className="browse-track" ref={trackRef} onScroll={syncArrows}>
          {items.map((item, idx) => (
            <React.Fragment key={item?.id ?? item?.name ?? idx}>
              {renderItem(item, idx)}
            </React.Fragment>
          ))}
        </div>

        {canNext && (
          <button
            type="button"
            className="browse-arrow right"
            onClick={() => scrollByDir(1)}
            aria-label={`Scroll ${title} right`}
          >
            <FiChevronRight />
          </button>
        )}
      </div>
    </section>
  )
}
