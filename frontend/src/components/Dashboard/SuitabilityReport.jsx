import React from 'react'

function pctText(n) {
  return n == null ? '—' : `${Number(n).toFixed(1)}%`
}

export default function SuitabilityReport({ suit }) {
  if (!suit) return null
  const blocking = suit.blocking_issues || []
  const warnings = [...(suit.warnings || []), ...(suit.warnings_from_profile || [])]

  return (
    <div className={`suitability-box ${suit.suitable ? 'is-ok' : 'is-blocked'}`}>
      <h3 className="suitability-heading">Dataset Readiness</h3>

      <div className={`suitability-banner ${suit.suitable ? 'is-ok' : 'is-blocked'}`}>
        <div className="suitability-status">
          {suit.suitable
            ? `Suitable for AutoML (Detected task: ${suit.task_type || 'Classification/Regression'})`
            : 'Dataset cannot be used yet. Resolve blocking issues below.'}
        </div>
        {suit.task_reason && <div className="suitability-reason">{suit.task_reason}</div>}
      </div>

      <div className="suitability-stats-grid">
        <div className="suitability-stat">
          <div className="suitability-stat-label">Rows</div>
          <div className="suitability-stat-value">{suit.rows?.toLocaleString()}</div>
        </div>
        <div className="suitability-stat">
          <div className="suitability-stat-label">Columns</div>
          <div className="suitability-stat-value">{suit.columns}</div>
        </div>
        <div className="suitability-stat">
          <div className="suitability-stat-label">Usable Features</div>
          <div className="suitability-stat-value">{suit.usable_feature_count}</div>
        </div>
        <div className="suitability-stat">
          <div className="suitability-stat-label">Missing Cells</div>
          <div className="suitability-stat-value">{pctText(suit.total_missing_percentage)}</div>
        </div>
      </div>

      {blocking.length > 0 && (
        <div className="suitability-list-block">
          <div className="suitability-list-title is-danger">Blocking Issues</div>
          <ul className="suitability-list is-danger">
            {blocking.map((b, i) => <li key={i}>{b}</li>)}
          </ul>
        </div>
      )}

      {warnings.length > 0 && (
        <div className="suitability-list-block">
          <div className="suitability-list-title is-warning">Warnings</div>
          <ul className="suitability-list">
            {warnings.map((w, i) => <li key={i}>{w}</li>)}
          </ul>
        </div>
      )}
    </div>
  )
}
