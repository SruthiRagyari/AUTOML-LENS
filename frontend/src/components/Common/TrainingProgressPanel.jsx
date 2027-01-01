import React from 'react'

const PHASE_LABEL = {
  preparing: 'Preparing data',
  training: 'Training model',
  optimizing: 'Tuning settings',
  refining: 'Finishing best model',
  scoring: 'Checking score',
  selecting: 'Picking best model',
  persisting: 'Saving model',
}

/**
 * Simple, honest progress message while training runs.
 * No empty charts, no fake percentage, and a clear Retry button on failure.
 */
export default function TrainingProgressPanel({ payload, onRetry, retrying = false }) {
  if (!payload) return null
  const p = payload.progress
  const expStatus = payload.experiment_status || p?.status || ''
  const queue = payload.queue || {}
  const errorMessage = payload.error_message || queue.error_message || p?.error || ''

  if (expStatus === 'failed') {
    return (
      <div className="simple-status-card is-error">
        <h3>Training failed</h3>
        <p>{errorMessage || 'Something went wrong while training this experiment.'}</p>
        {onRetry && (
          <button
            type="button"
            className="btn btn-primary"
            onClick={onRetry}
            disabled={retrying}
          >
            {retrying ? 'Starting...' : 'Retry training'}
          </button>
        )}
      </div>
    )
  }

  if (expStatus === 'queued') {
    const ahead = queue.jobs_ahead || 0
    return (
      <div className="simple-status-card">
        <h3>In queue</h3>
        <p>
          {ahead > 0
            ? `${ahead} ${ahead === 1 ? 'experiment is' : 'experiments are'} ahead of this one. Training will start automatically.`
            : 'Starting shortly. You can stay on this page or come back later.'}
        </p>
      </div>
    )
  }

  if (!p) {
    return (
      <div className="simple-status-card">
        <h3>{expStatus === 'training' ? 'Training in progress...' : 'Ready to train'}</h3>
        <p>
          {expStatus === 'training'
            ? 'Preparing your data and starting models now.'
            : 'Click Train to start building models for this dataset.'}
        </p>
      </div>
    )
  }

  const stageLabel = p.phase ? (PHASE_LABEL[p.phase] || p.phase) : 'Working'
  const completed = p.models_completed ?? 0
  const total = p.models_total ?? 0
  const elapsed = p.elapsed_seconds != null ? `${Math.round(p.elapsed_seconds)}s` : null

  return (
    <div className="simple-status-card">
      <h3>Training in progress</h3>
      <p>
        {stageLabel}
        {p.current_model_display_name ? ` · ${p.current_model_display_name}` : ''}
        {total > 0 ? ` · ${completed} of ${total} models done` : ''}
        {elapsed ? ` · ${elapsed}` : ''}
      </p>
      <p className="simple-status-hint">You can refresh or come back later — training keeps running on the server.</p>
    </div>
  )
}
