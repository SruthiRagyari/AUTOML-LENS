import React, { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { FiX } from 'react-icons/fi'
import { api } from '../services/api'
import Navbar from '../components/Layout/Navbar'
import ScrollRow, {
  DatasetTile,
  ExperimentTile,
  SkeletonRow,
  TileArtwork,
  formatScore,
} from '../components/Common/ScrollRow'
import '../styles/browse.css'

function BillboardBackdrop({ seed = 'automl-lens', featured = false }) {
  let h = 0
  for (let i = 0; i < seed.length; i++) h = (h * 31 + seed.charCodeAt(i)) >>> 0

  const cols = Array.from({ length: 24 }, (_, idx) => {
    const val = ((h >> (idx % 16)) ^ (idx * 53 + h)) % 100
    return 18 + (val % 68)
  })

  return (
    <div className="billboard-art" aria-hidden="true">
      <svg className="billboard-svg" viewBox="0 0 1440 720" preserveAspectRatio="xMidYMid slice">
        <rect width="1440" height="720" fill="#101010" />
        <g opacity="0.12">
          {Array.from({ length: 10 }).map((_, i) => (
            <line key={i} x1="0" y1={i * 72} x2="1440" y2={i * 72} stroke="#ffffff" strokeWidth="1" />
          ))}
        </g>
        <g transform="translate(520, 120)">
          {cols.map((pct, i) => {
            const barH = Math.round((pct / 100) * 480)
            const y = 520 - barH
            const isHighlight = featured && (i === 18 || i === 19)
            return (
              <rect
                key={i}
                x={i * 38}
                y={y}
                width="22"
                height={barH}
                fill={isHighlight ? '#e50914' : '#252525'}
                opacity={isHighlight ? '0.68' : '0.85'}
              />
            )
          })}
        </g>
      </svg>
      <div className="billboard-scrim" />
    </div>
  )
}

function ModelTile({ model, onSelect }) {
  const title = model.display_name || model.name || 'Model'
  const metricText =
    model.score !== null && model.score !== undefined
      ? formatScore(model.score)
      : model.task || 'model'
  return (
    <button type="button" className="browse-tile" onClick={() => onSelect(model)}>
      <div className="browse-tile-media">
        <TileArtwork
          seed={`model-${model.name}-${model.task}`}
          label={title}
          tag={model.task || 'model'}
          score={model.score ?? null}
          featured={Boolean(model.isBestWinner)}
        />
        <div className="browse-tile-hover-actions">
          <span className="tile-mini-btn primary">Details</span>
          <Link to="/models" className="tile-mini-btn" onClick={(e) => e.stopPropagation()}>
            Catalog
          </Link>
        </div>
      </div>
      <div className="browse-tile-footer">
        <p className="browse-tile-title">{title}</p>
        <span className="browse-tile-metric">{metricText}</span>
      </div>
    </button>
  )
}

function TileDetailModal({ item, datasetsById, onClose }) {
  const navigate = useNavigate()

  useEffect(() => {
    const onKey = (e) => {
      if (e.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])

  if (!item) return null

  const { kind, data } = item

  let eyebrow = ''
  let title = ''
  let stats = []
  let description = ''
  let actions = []
  let coverSeed = ''
  let coverScore = null
  let featured = false

  if (kind === 'experiment') {
    const ds = datasetsById[data.dataset_id]
    const dsName = ds?.original_filename || `Dataset #${data.dataset_id}`
    eyebrow = `${data.status || 'experiment'} · ${data.problem_type || 'auto'}`
    title = data.name || dsName
    coverSeed = `${title}-${data.id}`
    coverScore = data.best_score ?? null
    featured = data.status === 'completed'
    stats = [
      { label: 'Dataset', value: dsName },
      { label: 'Target', value: data.target_column || '—' },
      { label: 'Best model', value: data.best_model_name || 'Not trained yet' },
      { label: 'Score', value: formatScore(data.best_score) },
    ]
    if (data.primary_metric) {
      stats.push({ label: 'Metric', value: data.primary_metric })
    }
    actions = [
      { label: 'View results', primary: true, onClick: () => navigate(`/experiment/${data.id}`) },
    ]
    if (data.status === 'completed') {
      actions.push({ label: 'Predict', onClick: () => navigate('/predictions') })
    }
  } else if (kind === 'dataset') {
    eyebrow = 'dataset'
    title = data.original_filename || data.filename || `Dataset #${data.id}`
    coverSeed = `ds-${data.id}-${title}`
    stats = [
      { label: 'Rows', value: Number(data.rows || 0).toLocaleString() },
      { label: 'Columns', value: Number(data.columns || 0).toLocaleString() },
      {
        label: 'Size',
        value: data.file_size ? `${(Number(data.file_size) / 1024).toFixed(1)} KB` : '—',
      },
      { label: 'Profiled', value: data.has_profile ? 'Yes' : 'Not yet' },
    ]
    actions = [
      { label: 'Open datasets', primary: true, onClick: () => navigate('/datasets') },
      { label: 'Start experiment', onClick: () => navigate('/dashboard?new=1') },
    ]
  } else if (kind === 'model') {
    eyebrow = data.isBestWinner ? 'best model from experiment' : `model · ${data.task || 'tabular'}`
    title = data.display_name || data.name
    coverSeed = `model-${data.name}-${data.task}`
    coverScore = data.score ?? null
    featured = Boolean(data.isBestWinner)
    stats = [
      { label: 'Task', value: data.task || '—' },
      { label: 'Family', value: data.family || data.category || 'Registry' },
    ]
    if (data.score !== null && data.score !== undefined) {
      stats.push({ label: 'Score', value: formatScore(data.score) })
    }
    if (data.experimentName) {
      stats.push({ label: 'Experiment', value: data.experimentName })
    }
    description = data.description || ''
    actions = data.experimentId
      ? [
          { label: 'View experiment', primary: true, onClick: () => navigate(`/experiment/${data.experimentId}`) },
          { label: 'All models', onClick: () => navigate('/models') },
        ]
      : [{ label: 'Open model catalog', primary: true, onClick: () => navigate('/models') }]
  }

  return (
    <div
      className="tile-modal-backdrop"
      role="dialog"
      aria-modal="true"
      aria-label={title}
      onClick={(e) => {
        if (e.target === e.currentTarget) onClose()
      }}
    >
      <div className="tile-modal">
        <div className="tile-modal-cover">
          <button
            type="button"
            className="tile-modal-close"
            onClick={onClose}
            aria-label="Close details"
          >
            <FiX />
          </button>
          <TileArtwork seed={coverSeed} label={title} tag={eyebrow} score={coverScore} featured={featured} />
        </div>
        <div className="tile-modal-body">
          <p className="tile-modal-eyebrow">{eyebrow}</p>
          <h3 className="tile-modal-title">{title}</h3>
          <div className="tile-modal-grid">
            {stats.map((st) => (
              <div key={st.label}>
                <span className="tile-modal-stat-label">{st.label}</span>
                <span className="tile-modal-stat-value">{st.value}</span>
              </div>
            ))}
          </div>
          {description && <p className="tile-modal-desc">{description}</p>}
          <div className="tile-modal-actions">
            {actions.map((act) => (
              <button
                key={act.label}
                type="button"
                className={act.primary ? 'btn-primary-flat' : 'btn-secondary-flat'}
                onClick={act.onClick}
              >
                {act.label}
              </button>
            ))}
          </div>
        </div>
      </div>
    </div>
  )
}

export default function Landing() {
  const [experiments, setExperiments] = useState([])
  const [datasets, setDatasets] = useState([])
  const [catalog, setCatalog] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')
  const [selected, setSelected] = useState(null)

  useEffect(() => {
    let active = true
    Promise.allSettled([
      api.listExperiments(),
      api.listDatasets(),
      api.getModelsCatalog(),
    ]).then(([expRes, dsRes, catRes]) => {
      if (!active) return
      let anyError = false

      if (expRes.status === 'fulfilled') {
        const list = expRes.value.data?.experiments || expRes.value.data || []
        setExperiments(Array.isArray(list) ? list : [])
      } else {
        anyError = true
      }

      if (dsRes.status === 'fulfilled') {
        const list = dsRes.value.data?.datasets || dsRes.value.data || []
        setDatasets(Array.isArray(list) ? list : [])
      } else {
        anyError = true
      }

      if (catRes.status === 'fulfilled') {
        const raw = catRes.value.data
        const list = Array.isArray(raw)
          ? raw
          : [
              ...(raw?.classification || []).map((m) => ({ ...m, task: 'classification' })),
              ...(raw?.regression || []).map((m) => ({ ...m, task: 'regression' })),
            ]
        setCatalog(list)
      }

      if (anyError) {
        setError('Could not load data from the backend. Start the server and refresh.')
      }
      setLoading(false)
    })

    return () => {
      active = false
    }
  }, [])

  const datasetsById = useMemo(() => {
    const map = {}
    datasets.forEach((d) => {
      map[d.id] = d
    })
    return map
  }, [datasets])

  const completed = useMemo(
    () => experiments.filter((e) => e.status === 'completed'),
    [experiments]
  )

  const continueExperiments = useMemo(
    () => experiments.filter((e) => e.status !== 'completed'),
    [experiments]
  )

  const topPerforming = useMemo(
    () =>
      [...completed].sort(
        (a, b) => Number(b.best_score ?? -Infinity) - Number(a.best_score ?? -Infinity)
      ),
    [completed]
  )

  const featuredExp = topPerforming[0] || experiments[0] || null

  const bestModelsRow = useMemo(() => {
    if (completed.length > 0) {
      return completed
        .filter((e) => e.best_model_name)
        .map((e) => ({
          id: `exp-model-${e.id}`,
          name: e.best_model_name,
          display_name: e.best_model_name,
          task: e.problem_type,
          score: e.best_score,
          experimentId: e.id,
          experimentName: e.name || datasetsById[e.dataset_id]?.original_filename || `Experiment #${e.id}`,
          isBestWinner: true,
        }))
    }
    return catalog.slice(0, 12)
  }, [completed, catalog, datasetsById])

  const hasData = experiments.length > 0 || datasets.length > 0

  return (
    <div className="browse-page">
      <Navbar overlay />

      {loading ? (
        <>
          <section className="skeleton-billboard" aria-busy="true">
            <div>
              <div className="skeleton-block skeleton-eyebrow" />
              <div className="skeleton-block skeleton-headline" />
              <div className="skeleton-block skeleton-meta" />
              <div className="skeleton-block skeleton-btns" />
            </div>
          </section>
          <div className="browse-rows">
            <SkeletonRow title="Top performing" count={5} />
            <SkeletonRow title="Your datasets" count={5} />
          </div>
        </>
      ) : (
        <>
          {featuredExp ? (
            <section className="billboard">
              <BillboardBackdrop
                seed={`${featuredExp.id}-${featuredExp.name || featuredExp.target_column || ''}`}
                featured={featuredExp.status === 'completed'}
              />
              <div className="billboard-content">
                <p className="billboard-eyebrow">
                  {featuredExp.status === 'completed'
                    ? 'Latest completed experiment'
                    : `Experiment · ${featuredExp.status || 'pending'}`}
                </p>
                <h1 className="billboard-title">
                  {featuredExp.name ||
                    datasetsById[featuredExp.dataset_id]?.original_filename ||
                    `Experiment ${featuredExp.id}`}
                </h1>
                <p className="billboard-meta">
                  <span>
                    {datasetsById[featuredExp.dataset_id]?.original_filename ||
                      `Dataset #${featuredExp.dataset_id}`}
                  </span>
                  {featuredExp.best_model_name && (
                    <>
                      <span className="billboard-dot">/</span>
                      <span>{featuredExp.best_model_name}</span>
                    </>
                  )}
                  {featuredExp.best_score !== null && featuredExp.best_score !== undefined && (
                    <>
                      <span className="billboard-dot">/</span>
                      <span className="billboard-score">
                        {formatScore(featuredExp.best_score)}
                      </span>
                    </>
                  )}
                </p>
                <div className="billboard-actions">
                  <Link to={`/experiment/${featuredExp.id}`} className="btn-primary-flat">
                    View results
                  </Link>
                  {featuredExp.status === 'completed' ? (
                    <Link to="/predictions" className="btn-secondary-flat">
                      Predict
                    </Link>
                  ) : (
                    <Link to="/dashboard?new=1" className="btn-secondary-flat">
                      New experiment
                    </Link>
                  )}
                </div>
              </div>
            </section>
          ) : (
            <section className="billboard">
              <BillboardBackdrop seed="empty-state" featured={false} />
              <div className="billboard-content">
                <p className="billboard-eyebrow">AutoML-Lens</p>
                <h1 className="billboard-title">Upload your first dataset</h1>
                <p className="billboard-desc">
                  Add a CSV or Excel file to profile columns, compare models, tune parameters,
                  and explore explainable results.
                </p>
                <div className="billboard-actions">
                  <Link to="/datasets" className="btn-primary-flat">
                    Upload dataset
                  </Link>
                  <Link to="/assistant" className="btn-secondary-flat">
                    Open assistant
                  </Link>
                </div>
              </div>
            </section>
          )}

          {error && <div className="browse-error-banner">{error}</div>}

          <div className="browse-rows">
            {continueExperiments.length > 0 && (
              <ScrollRow
                title="Continue experiments"
                items={continueExperiments}
                countLabel={`${continueExperiments.length}`}
                renderItem={(exp) => (
                  <ExperimentTile
                    experiment={exp}
                    datasetName={datasetsById[exp.dataset_id]?.original_filename}
                    onSelect={(data) => setSelected({ kind: 'experiment', data })}
                  />
                )}
              />
            )}

            {topPerforming.length > 0 && (
              <ScrollRow
                title="Top performing"
                items={topPerforming}
                countLabel={`${topPerforming.length}`}
                renderItem={(exp, idx) => (
                  <ExperimentTile
                    experiment={exp}
                    datasetName={datasetsById[exp.dataset_id]?.original_filename}
                    featured={idx === 0}
                    onSelect={(data) => setSelected({ kind: 'experiment', data })}
                  />
                )}
              />
            )}

            <ScrollRow
              title="Your datasets"
              items={datasets}
              countLabel={datasets.length > 0 ? `${datasets.length}` : null}
              emptyText={!hasData ? 'No datasets uploaded yet.' : null}
              renderItem={(ds) => (
                <DatasetTile
                  dataset={ds}
                  onSelect={(data) => setSelected({ kind: 'dataset', data })}
                />
              )}
            />

            {bestModelsRow.length > 0 && (
              <ScrollRow
                title={completed.length > 0 ? "Best models" : "Model library"}
                items={bestModelsRow}
                countLabel={`${bestModelsRow.length}`}
                renderItem={(model) => (
                  <ModelTile
                    model={model}
                    onSelect={(data) => setSelected({ kind: 'model', data })}
                  />
                )}
              />
            )}
          </div>
        </>
      )}

      <footer className="browse-footer">
        <span className="netflix-brand-logo browse-footer-brand">AUTOML-LENS</span>
        <nav className="browse-footer-links" aria-label="Secondary navigation">
          <Link to="/models">Models</Link>
          <Link to="/predictions">Predictions</Link>
          <Link to="/reports">Reports</Link>
          <Link to="/history">History</Link>
          <Link to="/methodology">Methodology</Link>
          <Link to="/about">About</Link>
        </nav>
      </footer>

      <TileDetailModal
        item={selected}
        datasetsById={datasetsById}
        onClose={() => setSelected(null)}
      />
    </div>
  )
}
