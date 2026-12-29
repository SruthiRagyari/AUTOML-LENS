import React, { useState } from 'react'

/**
 * Renders the REAL per-trial Optuna history persisted at train time.
 * Only trials the backend actually recorded are shown: no progress bar, no
 * invented counts, no placeholder rows. A model whose search failed shows its
 * recorded status and the real error message instead of a trial table.
 */
export function OptunaTrials({ models }) {
  const [selected, setSelected] = useState(
    models.find(m => m.is_best)?.model_name || models[0]?.model_name
  )
  const model = models.find(m => m.model_name === selected)
  const trials = model?.optimization_history || []
  const opt = model?.optimization || {}

  if (!model) return null

  return (
    <div style={{ marginTop: 20 }}>
      <div className="section-title">Optuna Trials (real search history)</div>
      <div style={{ marginBottom: 10, display: 'flex', gap: 8, flexWrap: 'wrap' }}>
        {models.map(m => (
          <button
            key={m.model_name}
            className={m.model_name === selected ? 'btn btn-primary' : 'btn btn-secondary'}
            style={{ fontSize: 12, padding: '6px 10px' }}
            onClick={() => setSelected(m.model_name)}
          >
            {m.display_name}
          </button>
        ))}
      </div>

      <div style={{ fontSize: 13, marginBottom: 8, color: 'var(--text-secondary)' }}>
        {trials.length === 0 ? (
          <>No trials were run for this model ({opt.status || 'unknown'}).</>
        ) : (
          <>
            {trials.length} recorded trial{trials.length === 1 ? '' : 's'} ·
            metric <code>{opt.metric}</code> ·
            scoring <code>{opt.scoring}</code> ·
            study direction <code>{opt.direction}</code> ·
            reported metric <code>{opt.raw_direction}</code> ·
            {opt.n_folds_used} × {opt.cv_strategy} CV on the training split ·
            seed {opt.seed}
          </>
        )}
      </div>

      {opt.error && (
        <div className="alert alert-danger" style={{ marginBottom: 10, fontSize: 13 }}>
          Optimization status <strong>{opt.status}</strong>: {opt.error}
        </div>
      )}
      {opt.fold_note && (
        <div className="alert alert-warning" style={{ marginBottom: 10, fontSize: 13 }}>
          {opt.fold_note}
        </div>
      )}

      {trials.length > 0 && (
        <div className="table-container" style={{ maxHeight: 320, overflowY: 'auto' }}>
          <table>
            <thead>
              <tr><th>Trial</th><th>Status</th><th>CV Score</th><th>Duration (s)</th><th>Params</th><th>Error</th></tr>
            </thead>
            <tbody>
              {trials.map(t => (
                <tr key={t.trial_number}>
                  <td>{t.trial_number}</td>
                  <td>{t.status}</td>
                  <td>{t.score != null ? t.score.toFixed(6) : '—'}</td>
                  <td>{t.duration?.toFixed(3)}</td>
                  <td style={{ fontSize: 11, maxWidth: 320, overflow: 'hidden', textOverflow: 'ellipsis', whiteSpace: 'nowrap' }}>
                    {Object.entries(t.params || {}).map(([k, v]) => `${k}=${v}`).join(', ') || '—'}
                  </td>
                  <td style={{ fontSize: 11, color: 'var(--danger)' }}>{t.error || ''}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </div>
  )
}

