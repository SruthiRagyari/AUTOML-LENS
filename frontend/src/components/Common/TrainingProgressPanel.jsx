import React, { useEffect, useState } from 'react'

const PIPELINE_STEPS = [
  {
    key: 'checking',
    label: 'Checking data',
    detail: 'We are reading your rows and columns, checking for missing values, and separating a hidden test group so the final score is fair.',
  },
  {
    key: 'cleaning',
    label: 'Cleaning',
    detail: 'We are filling blank cells, turning categories into numbers the computer can read, and removing ID columns like CustomerID.',
  },
  {
    key: 'trying',
    label: 'Trying models',
    detail: 'We are training several different machine learning models and adjusting their settings to see which ones learn your data best.',
  },
  {
    key: 'comparing',
    label: 'Comparing',
    detail: 'We are testing each model fairly on repeated slices of your training data (cross-validation) so luck does not decide the winner.',
  },
  {
    key: 'picking',
    label: 'Picking the best',
    detail: 'We are choosing the top-performing model using only those fair practice scores, never peeking at the final test group.',
  },
  {
    key: 'reporting',
    label: 'Writing report',
    detail: 'We are measuring the final test score, finding which columns mattered most, and saving your model so you can make predictions.',
  },
]

const METRIC_SHORT = {
  f1_weighted: 'F1',
  accuracy: 'Accuracy',
  roc_auc: 'ROC-AUC',
  balanced_accuracy: 'Balanced acc.',
  r2: 'R²',
  neg_root_mean_squared_error: 'RMSE',
  neg_mean_absolute_error: 'MAE',
  neg_mean_squared_error: 'MSE',
}

function phaseToStepIndex(phase, expStatus) {
  if (expStatus === 'completed' || phase === 'done') return 6
  switch (phase) {
    case 'preparing':
      return 0
    case 'cleaning':
      return 1
    case 'training':
    case 'optimizing':
    case 'refining':
      return 2
    case 'scoring':
      return 3
    case 'selecting':
      return 4
    case 'persisting':
      return 5
    default:
      return 0
  }
}

function formatScore(score, metric) {
  if (typeof score !== 'number' || !Number.isFinite(score)) return null
  const label = METRIC_SHORT[metric] || 'Score'
  const val = metric && metric.startsWith('neg_') ? Math.abs(score) : score
  return `${label} ${val.toFixed(4)}`
}

function formatElapsed(sec) {
  if (typeof sec !== 'number' || !Number.isFinite(sec) || sec < 0) return '0s'
  const s = Math.floor(sec)
  if (s < 60) return `${s}s`
  const m = Math.floor(s / 60)
  const r = s % 60
  return `${m}m ${r}s`
}

/**
 * Animated 6-step pipeline driven strictly by real backend job status.
 * Shows no invented percentages or ETAs; ticks measured elapsed time locally.
 */
export default function TrainingProgressPanel({ payload, onRetry, retrying = false }) {
  const p = payload?.progress || null
  const expStatus = payload?.experiment_status || p?.status || ''
  const queue = payload?.queue || {}
  const errorMessage = payload?.error_message || queue.error_message || p?.error || ''
  const serverElapsed = typeof p?.elapsed_seconds === 'number' ? p.elapsed_seconds : null

  const [displayElapsed, setDisplayElapsed] = useState(serverElapsed ?? 0)

  useEffect(() => {
    if (serverElapsed != null) setDisplayElapsed(serverElapsed)
  }, [serverElapsed])

  const isRunning = expStatus === 'training' || expStatus === 'running'

  useEffect(() => {
    if (!isRunning) return undefined
    const timer = setInterval(() => {
      setDisplayElapsed((prev) => prev + 1)
    }, 1000)
    return () => clearInterval(timer)
  }, [isRunning])

  if (!payload) return null

  if (expStatus === 'failed') {
    const failedIdx = phaseToStepIndex(p?.phase, 'failed')
    return (
      <div className="train-pipeline-card" role="alert">
        <div className="train-pipeline-header">
          <h3>Training stopped before finishing</h3>
          {serverElapsed != null && <span className="train-elapsed">Elapsed: {formatElapsed(serverElapsed)}</span>}
        </div>
        <ol className="pipeline-steps" aria-label="Training steps">
          {PIPELINE_STEPS.map((step, i) => (
            <li
              key={step.key}
              className={`pipeline-step ${i < failedIdx ? 'is-done' : i === failedIdx ? 'is-error' : ''}`}
            >
              <span className="pipeline-step-dot" aria-hidden="true" />
              <span className="pipeline-step-label">{step.label}</span>
            </li>
          ))}
        </ol>
        <div className="pipeline-step-desc">
          <strong>What went wrong:</strong>{' '}
          {errorMessage || 'Something unexpected happened while training this experiment.'}
          <br />
          <span>Tip: Check that your file has at least 20 rows and the target column has more than one value, then retry.</span>
        </div>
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
      <div className="train-pipeline-card" role="status" aria-live="polite">
        <div className="train-pipeline-header">
          <h3>Waiting in line to start</h3>
          <span className="train-elapsed">Queued</span>
        </div>
        <ol className="pipeline-steps" aria-label="Training steps">
          {PIPELINE_STEPS.map((step, i) => (
            <li key={step.key} className={`pipeline-step ${i === 0 ? 'is-active' : ''}`}>
              <span className="pipeline-step-dot" aria-hidden="true" />
              <span className="pipeline-step-label">{step.label}</span>
            </li>
          ))}
        </ol>
        <div className="pipeline-step-desc">
          {ahead > 0
            ? `${ahead} ${ahead === 1 ? 'experiment is' : 'experiments are'} ahead of this one. Your run will start automatically as soon as it is your turn.`
            : 'Your experiment is next in line and should start shortly. You can refresh or leave this page — it keeps running on the server.'}
        </div>
      </div>
    )
  }

  const activeIdx = phaseToStepIndex(p?.phase, expStatus)
  const clampedActive = Math.min(activeIdx, PIPELINE_STEPS.length - 1)
  const activeStep = PIPELINE_STEPS[clampedActive]
  const models = Array.isArray(p?.models) ? p.models : []
  const completedCount = p?.models_completed ?? 0
  const totalCount = p?.models_total ?? models.length

  return (
    <div className="train-pipeline-card" role="status" aria-live="polite">
      <div className="train-pipeline-header">
        <h3>
          {expStatus === 'completed'
            ? 'Training finished'
            : `Building your models${p?.current_model_display_name ? ` · ${p.current_model_display_name}` : ''}`}
        </h3>
        <span className="train-elapsed">
          Elapsed: {formatElapsed(displayElapsed)}
          {totalCount > 0 ? ` · ${completedCount} of ${totalCount} models done` : ''}
        </span>
      </div>

      <ol className="pipeline-steps" aria-label="Training pipeline progress">
        {PIPELINE_STEPS.map((step, i) => {
          const done = i < activeIdx
          const active = i === activeIdx && expStatus !== 'completed'
          return (
            <li
              key={step.key}
              className={`pipeline-step ${done ? 'is-done' : active ? 'is-active' : ''}`}
              aria-current={active ? 'step' : undefined}
            >
              <span className="pipeline-step-dot" aria-hidden="true" />
              <span className="pipeline-step-label">{step.label}</span>
            </li>
          )
        })}
      </ol>

      <div className="pipeline-step-desc">
        <strong>{expStatus === 'completed' ? 'All done:' : `${activeStep.label}:`}</strong>{' '}
        {expStatus === 'completed'
          ? 'Every step finished. Scroll down to see the winning model, how good it is, and make a prediction.'
          : activeStep.detail}
        {isRunning && (
          <div style={{ marginTop: 6, fontSize: '0.84rem', color: '#9e9e9e' }}>
            You can refresh this page or come back later — training keeps running in the background.
          </div>
        )}
      </div>

      {models.length > 0 && (
        <div className="live-model-grid" aria-label="Model progress cards">
          {models.map((m) => {
            const st = m.status || 'queued'
            const scoreLabel = formatScore(m.score, m.metric)
            const statusText =
              st === 'completed'
                ? 'Done'
                : st === 'running'
                ? m.phase === 'scoring'
                  ? 'Comparing...'
                  : 'Trying...'
                : st === 'failed'
                ? 'Skipped'
                : 'Waiting'
            return (
              <div
                key={m.model_name}
                className={`live-model-card ${st === 'running' ? 'is-running' : st === 'completed' ? 'is-done' : st === 'failed' ? 'is-failed' : ''}`}
              >
                <span className="live-model-name">{m.display_name || m.model_name}</span>
                <div className="live-model-meta">
                  <span>{statusText}</span>
                  {scoreLabel ? (
                    <span className="live-model-score">{scoreLabel}</span>
                  ) : m.elapsed_seconds != null ? (
                    <span>{formatElapsed(m.elapsed_seconds)}</span>
                  ) : null}
                </div>
              </div>
            )
          })}
        </div>
      )}
    </div>
  )
}
