import React, { useEffect, useMemo, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { FiX } from 'react-icons/fi'
import { api } from '../services/api'
import Navbar from '../components/Layout/Navbar'
import FirstTimeTour from '../components/Common/FirstTimeTour'
import SampleDatasetsSection from '../components/Common/SampleDatasetsSection'
import ScrollRow, {
  DatasetTile,
  ExperimentTile,
  SkeletonRow,
  TileArtwork,
  formatMetricScore,
  shortMetricLabel,
} from '../components/Common/ScrollRow'
import '../styles/browse.css'

function ModelScoresChart({ results }) {
  if (!results || !Array.isArray(results.models)) return null
  const metric = results.primary_metric

  const rows = results.models
    .filter((m) => m.status === 'COMPLETED')
    .map((m) => {
      const score =
        m.optimized_metrics?.[metric] ??
        m.baseline_metrics?.[metric] ??
        null
      return {
        name: m.display_name || m.model_name,
        score: typeof score === 'number' && Number.isFinite(score) ? score : null,
        isBest: Boolean(m.is_best),
      }
    })
    .filter((r) => r.score !== null)
    .sort((a, b) => b.score - a.score)
    .slice(0, 5)

  if (rows.length === 0) return null

  const winner = rows.find((r) => r.isBest)
  const highestTest = rows[0]
  const winnerNotBestTest = Boolean(winner && highestTest && winner.name !== highestTest.name && highestTest.score > winner.score)
  const winnerCvScore = results.selection?.selected_model_cv_score ?? results.research_evaluation?.winner_cv_score ?? null
  const maxAbs = Math.max(...rows.map((r) => Math.abs(r.score)), 0.001)
  const metricLabel = shortMetricLabel(metric)

  return (
    <div className="billboard-chart" aria-label="Model scores chart">
      <div className="billboard-chart-header">
        <h2 className="billboard-chart-title">Model test scores</h2>
        {metricLabel && <span className="billboard-chart-metric">{metricLabel}</span>}
      </div>
      <div className="billboard-chart-list">
        {rows.map((r) => {
          const widthPct = Math.max(8, Math.min(100, (Math.max(0, r.score) / maxAbs) * 100))
          return (
            <div key={r.name} className="billboard-bar-row">
              <span className={`billboard-bar-name ${r.isBest ? 'is-best' : ''}`} title={r.name}>
                {r.name}{r.isBest ? ' (chosen)' : ''}
              </span>
              <div className="billboard-bar-track" aria-hidden="true">
                <div
                  className={`billboard-bar-fill ${r.isBest ? 'is-best' : ''}`}
                  style={{ width: `${widthPct}%` }}
                />
              </div>
              <span className="billboard-bar-score">
                {formatMetricScore(r.score, metric)}
              </span>
            </div>
          )
        })}
      </div>
      {winnerNotBestTest && (
        <p className="billboard-cv-note">
          <strong>{winner.name}</strong> was chosen by cross-validation (CV) score
          {winnerCvScore != null ? ` (${metricLabel} ${Number(winnerCvScore).toFixed(3)})` : ''},
          while <strong>{highestTest.name}</strong> had the higher held-out test score
          ({formatMetricScore(highestTest.score, metric)}). The test split is only used after selection.
        </p>
      )}
    </div>
  )
}

function ModelTile({ model, onSelect }) {
  const title = model.display_name || model.name || 'Model'
  const subtitle = model.experimentName || model.family || model.task || 'Model'
  const metricText =
    model.score !== null && model.score !== undefined
      ? formatMetricScore(model.score, model.primary_metric)
      : model.task || 'model'

  return (
    <button type="button" className="browse-tile" onClick={() => onSelect(model)}>
      <div className="browse-tile-media">
        <TileArtwork
          seed={model.datasetName || `${model.name}-${model.task}`}
          label={title}
          tag={model.task || 'model'}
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
        <p className="browse-tile-title">{subtitle}</p>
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
  let featured = false

  if (kind === 'experiment') {
    const ds = datasetsById[data.dataset_id]
    const dsName = ds?.original_filename || `Dataset #${data.dataset_id}`
    eyebrow = `${data.status || 'experiment'} · ${data.problem_type || 'auto'}`
    title = data.name || dsName
    coverSeed = dsName
    featured = data.status === 'completed'
    stats = [
      { label: 'Dataset', value: dsName },
      { label: 'Target', value: data.target_column || '—' },
      { label: 'Best model', value: data.best_model_name || 'Not trained yet' },
      { label: 'Score', value: formatMetricScore(data.best_score, data.primary_metric) },
    ]
    actions = [
      { label: 'View results', primary: true, onClick: () => navigate(`/experiment/${data.id}`) },
    ]
    if (data.status === 'completed') {
      actions.push({ label: 'Predict', onClick: () => navigate('/predictions') })
    }
  } else if (kind === 'dataset') {
    eyebrow = 'dataset'
    title = data.original_filename || data.filename || `Dataset #${data.id}`
    coverSeed = title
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
    eyebrow = data.isBestWinner ? 'best model' : `model · ${data.task || 'tabular'}`
    title = data.display_name || data.name
    coverSeed = data.datasetName || `${data.name}-${data.task}`
    featured = Boolean(data.isBestWinner)
    stats = [
      { label: 'Task', value: data.task || '—' },
      { label: 'Family', value: data.family || data.category || 'Registry' },
    ]
    if (data.score !== null && data.score !== undefined) {
      stats.push({ label: 'Score', value: formatMetricScore(data.score, data.primary_metric) })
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
          <TileArtwork seed={coverSeed} label={title} tag={eyebrow} featured={featured} />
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
  const [featuredResults, setFeaturedResults] = useState(null)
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

  const classificationExps = useMemo(
    () =>
      completed
        .filter((e) => e.problem_type === 'classification')
        .sort((a, b) => Number(b.best_score ?? -Infinity) - Number(a.best_score ?? -Infinity)),
    [completed]
  )

  const regressionExps = useMemo(
    () =>
      completed
        .filter((e) => e.problem_type === 'regression')
        .sort((a, b) => Number(b.best_score ?? -Infinity) - Number(a.best_score ?? -Infinity)),
    [completed]
  )

  const featuredExp =
    completed.find((e) => String(e.name || '').trim().toLowerCase() === 'customer churn') ||
    classificationExps[0] ||
    regressionExps[0] ||
    experiments[0] ||
    null

  useEffect(() => {
    let active = true
    if (!featuredExp || featuredExp.status !== 'completed') {
      setFeaturedResults(null)
      return undefined
    }
    api
      .getResults(featuredExp.id)
      .then((res) => {
        if (active) setFeaturedResults(res.data || null)
      })
      .catch(() => {
        if (active) setFeaturedResults(null)
      })
    return () => {
      active = false
    }
  }, [featuredExp?.id, featuredExp?.status])

  const bestModelsRow = useMemo(() => {
    if (completed.length > 0) {
      return completed
        .filter((e) => e.best_model_name)
        .map((e) => {
          const dsName = datasetsById[e.dataset_id]?.original_filename
          return {
            id: `exp-model-${e.id}`,
            name: e.best_model_name,
            display_name: e.best_model_name,
            task: e.problem_type,
            primary_metric: e.primary_metric,
            score: e.best_score,
            datasetName: dsName,
            experimentId: e.id,
            experimentName: e.name || dsName || `Experiment #${e.id}`,
            isBestWinner: true,
          }
        })
    }
    return catalog.slice(0, 12)
  }, [completed, catalog, datasetsById])

  const hasData = experiments.length > 0 || datasets.length > 0

  return (
    <div className="browse-page">
      <FirstTimeTour />
      <Navbar overlay />

      {loading ? (
        <>
          <section className="skeleton-billboard" aria-busy="true">
            <div className="skeleton-block skeleton-eyebrow" />
            <div className="skeleton-block skeleton-headline" />
            <div className="skeleton-block skeleton-meta" />
            <div className="skeleton-block skeleton-btns" />
          </section>
          <div className="browse-rows">
            <SkeletonRow title="Classification" count={5} />
            <SkeletonRow title="Regression" count={5} />
          </div>
        </>
      ) : (
        <>
          <section className="home-hero-band">
            <div className="home-hero-inner">
              <div>
                <h1 className="home-hero-title">From spreadsheet to prediction</h1>
                <p className="home-hero-sentence">
                  Turn any spreadsheet into a tested machine learning model and plain-English predictions without writing code.
                </p>
                <div className="billboard-actions">
                  <a href="#samples" className="btn-primary-flat">
                    Try a sample
                  </a>
                  <Link to="/datasets" className="btn-secondary-flat">
                    Upload your data
                  </Link>
                </div>
              </div>
              <div className="home-flow-card" aria-label="How AutoML-Lens works">
                <ol className="home-flow-strip">
                  <li className="home-flow-node">1. Data</li>
                  <li className="home-flow-node">2. Models compete</li>
                  <li className="home-flow-node">3. Best model</li>
                  <li className="home-flow-node">4. Predict</li>
                </ol>
                <p className="home-flow-caption">
                  Checked fairly on repeated practice slices before touching the hidden test group.
                </p>
              </div>
            </div>
          </section>

          <section className="home-how-section">
            <h2>How it works</h2>
            <div className="home-steps-3">
              <div className="home-step-3-card">
                <div className="home-step-3-num">Step 1</div>
                <h3>Pick or upload data</h3>
                <p>Start with a built-in practice dataset or upload your own CSV/Excel file (up to 50 MB).</p>
              </div>
              <div className="home-step-3-card">
                <div className="home-step-3-num">Step 2</div>
                <h3>Train and compare fairly</h3>
                <p>AutoML-Lens cleans your columns, removes ID columns, and watches models compete live.</p>
              </div>
              <div className="home-step-3-card">
                <div className="home-step-3-num">Step 3</div>
                <h3>Understand and predict</h3>
                <p>Read the plain-language summary, check warnings, download a report, or try new predictions.</p>
              </div>
            </div>
          </section>

          <SampleDatasetsSection id="samples" title="Try a sample dataset" />

          {featuredExp && (
            <div className="home-continue-wrap">
              <h2 className="home-continue-title">Continue where you left off</h2>
            </div>
          )}

          {featuredExp ? (
            <section className="billboard">
              <div className={`billboard-inner ${featuredResults ? '' : 'is-single'}`}>
                <div className="billboard-content">
                  <p className="billboard-eyebrow">
                    {featuredExp.status === 'completed'
                      ? 'Featured experiment'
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
                          {formatMetricScore(featuredExp.best_score, featuredExp.primary_metric)}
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

                {featuredResults && <ModelScoresChart results={featuredResults} />}
              </div>
            </section>
          ) : null}

          {error && <div className="browse-error-banner">{error}</div>}

          <div className="browse-rows">
            {continueExperiments.length > 0 && (
              <ScrollRow
                title="Continue experiments"
                items={continueExperiments}
                renderItem={(exp) => (
                  <ExperimentTile
                    experiment={exp}
                    datasetName={datasetsById[exp.dataset_id]?.original_filename}
                    onSelect={(data) => setSelected({ kind: 'experiment', data })}
                  />
                )}
              />
            )}

            {classificationExps.length > 0 && (
              <ScrollRow
                title="Classification"
                items={classificationExps}
                renderItem={(exp) => (
                  <ExperimentTile
                    experiment={exp}
                    datasetName={datasetsById[exp.dataset_id]?.original_filename}
                    featured={featuredExp?.id === exp.id}
                    onSelect={(data) => setSelected({ kind: 'experiment', data })}
                  />
                )}
              />
            )}

            {regressionExps.length > 0 && (
              <ScrollRow
                title="Regression"
                items={regressionExps}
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
              emptyText={!hasData ? 'No datasets uploaded yet.' : null}
              renderItem={(ds) => (
                <DatasetTile
                  dataset={ds}
                  onSelect={(data) => setSelected({ kind: 'dataset', data })}
                />
              )}
            />

            {completed.length > 0 && bestModelsRow.length > 0 && (
              <ScrollRow
                title="Best models"
                items={bestModelsRow}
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
