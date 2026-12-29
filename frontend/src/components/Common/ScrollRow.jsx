import React, { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { FiChevronLeft, FiChevronRight } from 'react-icons/fi'
import '../../styles/browse.css'

function hashSeed(seed = '') {
  let h = 0
  const text = String(seed)
  for (let i = 0; i < text.length; i++) {
    h = (h * 31 + text.charCodeAt(i)) >>> 0
  }
  return h
}

export function tileGradient(seed = '') {
  const h = hashSeed(seed) % 360
  return `linear-gradient(135deg, hsl(${h}, 28%, 18%), #141414)`
}

/** Deterministic monochrome/crimson 16:9 poster cover using real metadata. */
export function TileArtwork({ seed = '', label = '', tag = '', score = null, featured = false }) {
  const h = hashSeed(seed)
  const bars = Array.from({ length: 12 }, (_, idx) => {
    const val = ((h >> (idx % 16)) ^ (idx * 37 + h)) % 100
    const normalized = score !== null && Number.isFinite(score) && idx === 11
      ? Math.max(20, Math.min(95, Math.abs(score <= 1 ? score * 100 : score) % 100))
      : 18 + (val % 66)
    return normalized
  })
  const accentIdx = featured ? 11 : h % bars.length

  return (
    <svg
      className="browse-tile-svg"
      viewBox="0 0 320 180"
      preserveAspectRatio="xMidYMid slice"
      aria-hidden="true"
    >
      <rect width="320" height="180" fill="#181818" />
      <g opacity="0.16">
        <line x1="0" y1="45" x2="320" y2="45" stroke="#ffffff" strokeWidth="1" />
        <line x1="0" y1="90" x2="320" y2="90" stroke="#ffffff" strokeWidth="1" />
        <line x1="0" y1="135" x2="320" y2="135" stroke="#ffffff" strokeWidth="1" />
      </g>
      <g>
        {bars.map((heightPct, idx) => {
          const barH = Math.round((heightPct / 100) * 112)
          const x = 18 + idx * 24
          const y = 152 - barH
          const isAccent = idx === accentIdx
          return (
            <rect
              key={idx}
              x={x}
              y={y}
              width="14"
              height={barH}
              rx="1"
              fill={isAccent && featured ? '#e50914' : isAccent ? '#5a5a5a' : '#2a2a2a'}
            />
          )
        })}
      </g>
      {featured && <rect x="0" y="0" width="320" height="3" fill="#e50914" />}
      {tag && (
        <text
          x="18"
          y="28"
          fill="#9a9a9a"
          fontFamily="Inter, sans-serif"
          fontSize="10"
          fontWeight="600"
          letterSpacing="1.6"
        >
          {String(tag).toUpperCase().slice(0, 38)}
        </text>
      )}
      {label && (
        <text
          x="18"
          y="168"
          fill="#e5e5e5"
          fontFamily="Bebas Neue, Impact, sans-serif"
          fontSize="24"
          letterSpacing="1"
          opacity="0.22"
        >
          {String(label).toUpperCase().slice(0, 26)}
        </text>
      )}
    </svg>
  )
}

/** Format a single headline metric for a tile cleanly without fabricating values. */
export function formatScore(value) {
  if (value === null || value === undefined || value === '') return '—'
  const n = Number(value)
  if (!Number.isFinite(n)) return '—'
  return Math.abs(n) >= 10 ? n.toFixed(2) : n.toFixed(3)
}

/** Backwards-compatible ExperimentTile used by History.jsx */
export function ExperimentTile({ experiment, datasetName, onSelect, featured = false }) {
  const title = experiment.name || datasetName || `Experiment ${experiment.id}`
  const metricText =
    experiment.best_score !== null && experiment.best_score !== undefined
      ? formatScore(experiment.best_score)
      : String(experiment.status || 'pending').toUpperCase()
  const tag = experiment.problem_type || experiment.status || 'experiment'

  const content = (
    <>
      <div className="browse-tile-media">
        <TileArtwork
          seed={`${title}-${experiment.id}-${tag}`}
          label={datasetName || title}
          tag={tag}
          score={experiment.best_score}
          featured={featured}
        />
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
        <p className="browse-tile-title">{title}</p>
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

/** Backwards-compatible DatasetTile used by History.jsx */
export function DatasetTile({ dataset, onSelect }) {
  const title = dataset.original_filename || dataset.filename || `Dataset ${dataset.id}`
  const rows = Number.isFinite(Number(dataset.rows))
    ? `${Number(dataset.rows).toLocaleString()} rows`
    : 'Dataset'

  const content = (
    <>
      <div className="browse-tile-media">
        <TileArtwork seed={`ds-${dataset.id}-${title}`} label={title} tag="dataset" />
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
        <p className="browse-tile-title">{title}</p>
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
  countLabel = null,
}) {
  const trackRef = useRef(null)
  const [canPrev, setCanPrev] = useState(false)
  const [canNext, setCanNext] = useState(false)

  const syncArrows = () => {
    const el = trackRef.current
    if (!el) return
    setCanPrev(el.scrollLeft > 4)
    setCanNext(el.scrollLeft + el.clientWidth < el.scrollWidth - 4)
  }

  useEffect(() => {
    syncArrows()
    window.addEventListener('resize', syncArrows)
    return () => window.removeEventListener('resize', syncArrows)
  }, [items.length, loading])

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
        {countLabel && <span className="browse-row-count">{countLabel}</span>}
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
