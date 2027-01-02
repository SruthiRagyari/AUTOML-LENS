import React, { useEffect, useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../../services/api'

export default function SampleDatasetsSection({ id = 'samples', title = 'Try a sample dataset' }) {
  const [samples, setSamples] = useState([])
  const [busyKey, setBusyKey] = useState('')
  const [error, setError] = useState('')
  const navigate = useNavigate()

  useEffect(() => {
    let active = true
    api.listSampleDatasets()
      .then((res) => {
        if (active) setSamples(res.data?.samples || [])
      })
      .catch(() => {
        if (active) setError('Could not load sample datasets right now.')
      })
    return () => { active = false }
  }, [])

  const handleUseSample = async (key) => {
    setError('')
    setBusyKey(key)
    try {
      const res = await api.useSampleDataset(key)
      const dsId = res.data?.id || res.data?.dataset?.id
      if (dsId) {
        navigate(`/dashboard?new=1&dataset_id=${dsId}`)
      }
    } catch (err) {
      setError(err.response?.data?.detail || 'Could not add this sample dataset. Please try again.')
    } finally {
      setBusyKey('')
    }
  }

  return (
    <section className="samples-section" id={id}>
      <div className="samples-header">
        <h2>{title}</h2>
        <p>Built-in practice tables from scikit-learn — no download needed. Picking one adds a private copy to your account.</p>
      </div>
      {error && <div className="auth-alert error" role="alert" style={{ marginBottom: 14 }}>{error}</div>}
      <div className="samples-grid">
        {samples.map((s) => (
          <article key={s.key} className="sample-card">
            <div className="sample-card-top">
              <span className="sample-badge">{s.badge || 'Sample data'}</span>
              <span className="sample-task-tag">
                {s.problem_type === 'regression' ? 'Regression' : 'Classification'}
              </span>
            </div>
            <h3 className="sample-card-title">{s.title}</h3>
            <p className="sample-card-desc">{s.description}</p>
            <dl className="sample-meta">
              <div><dt>Size</dt><dd>{s.rows} rows · {s.columns} columns</dd></div>
              <div><dt>Predicts</dt><dd>{s.predicts}</dd></div>
              <div><dt>Source</dt><dd>{s.source}</dd></div>
            </dl>
            {s.warning && (
              <p className="sample-warning" role="note">{s.warning}</p>
            )}
            <button
              type="button"
              className="btn-netflix-primary sample-use-btn"
              onClick={() => handleUseSample(s.key)}
              disabled={Boolean(busyKey)}
            >
              {busyKey === s.key ? 'Opening...' : 'Use this'}
            </button>
          </article>
        ))}
      </div>
    </section>
  )
}
