import React, { useState, useEffect, useRef, useCallback } from 'react'
import { Link, useParams } from 'react-router-dom'
import { api } from '../services/api'
import { FiDownload, FiRefreshCw } from 'react-icons/fi'
import ModelComparison from '../components/Charts/ModelComparison'
import FeatureImportance from '../components/Charts/FeatureImportance'
import ConfusionMatrix from '../components/Charts/ConfusionMatrix'
import StatusBadge from '../components/Common/StatusBadge'
import LoadingSpinner from '../components/Common/LoadingSpinner'
import TrainingProgressPanel from '../components/Common/TrainingProgressPanel'
import InfoTooltip from '../components/Common/InfoTooltip'
import { ModelFusionSection } from '../components/Experiment/ModelFusionSection'
import { MultiSeedBenchmarkSection } from '../components/Experiment/MultiSeedBenchmarkSection'
import { PipelinePlanSection } from '../components/Experiment/PipelinePlanSection'
import { OptunaTrials } from '../components/Experiment/OptunaTrials'

const METRIC_LABELS = {
  accuracy: 'Accuracy',
  precision_weighted: 'Precision',
  recall_weighted: 'Recall',
  f1_weighted: 'F1',
  balanced_accuracy: 'Balanced accuracy',
  roc_auc: 'ROC-AUC',
  pr_auc: 'PR-AUC',
  r2: 'R²',
  mse: 'MSE',
  rmse: 'RMSE',
  mae: 'MAE',
  mape: 'MAPE (%)',
}

const DISPLAY_METRICS = {
  classification: ['accuracy', 'precision_weighted', 'recall_weighted', 'f1_weighted', 'balanced_accuracy', 'roc_auc', 'pr_auc'],
  regression: ['r2', 'rmse', 'mae', 'mse', 'mape'],
}

const TABS = [
  { key: 'results', label: 'Results' },
  { key: 'predict', label: 'Predict' },
  { key: 'report', label: 'Report' },
]

function getModelCvScore(model) {
  if (!model) return null
  if (typeof model.selection_score === 'number' && Number.isFinite(model.selection_score)) {
    return model.selection_score
  }
  if (typeof model.cv_score === 'number' && Number.isFinite(model.cv_score)) {
    return model.cv_score
  }
  if (Array.isArray(model.cv_scores)) {
    const nums = model.cv_scores.filter((v) => typeof v === 'number' && Number.isFinite(v))
    if (nums.length) return nums.reduce((a, b) => a + b, 0) / nums.length
  }
  return null
}

function realMetrics(metrics, problemType) {
  if (!metrics) return []
  const keys = DISPLAY_METRICS[problemType] || DISPLAY_METRICS.classification
  return keys
    .filter((k) => typeof metrics[k] === 'number' && Number.isFinite(metrics[k]))
    .map((k) => ({ key: k, label: METRIC_LABELS[k] || k, value: metrics[k] }))
}

function BenchmarkEvaluationSection({ results }) {
  const evalData = results?.research_evaluation
  if (!evalData) return null
  const isLlm = evalData.condition === 'llm_assisted'
  const repro = evalData.reproducibility || {}

  return (
    <div className="adv-subsection">
      <h4>Evaluation &amp; reproducibility</h4>
      <div className="adv-kv-grid">
        <div><span>Mode</span><strong>{isLlm ? 'LLM-assisted' : 'Deterministic fallback'}</strong></div>
        <div><span>Winner type</span><strong>{evalData.winner_type === 'ensemble' ? 'Ensemble' : 'Single model'}</strong></div>
        {repro.seed != null && <div><span>Seed</span><strong>{repro.seed}</strong></div>}
        {repro.dataset_hash && <div><span>Dataset hash</span><strong className="mono">{String(repro.dataset_hash).slice(0, 12)}</strong></div>}
        {repro.git_commit && <div><span>Commit</span><strong className="mono">{String(repro.git_commit).slice(0, 8)}</strong></div>}
        {repro.holdout_fraction != null && <div><span>Holdout split</span><strong>{Math.round(repro.holdout_fraction * 100)}%</strong></div>}
      </div>
    </div>
  )
}

export default function Experiment() {
  const { id } = useParams()
  const [exp, setExp] = useState(null)
  const [activeTab, setActiveTab] = useState('results')
  const [loading, setLoading] = useState(true)
  const [actionLoading, setActionLoading] = useState(false)
  const [error, setError] = useState('')
  const [profile, setProfile] = useState(null)
  const [llmAnalysis, setLlmAnalysis] = useState(null)
  const [results, setResults] = useState(null)
  const [explainability, setExplainability] = useState(null)
  const [progress, setProgress] = useState(null)
  const [inputSchema, setInputSchema] = useState([])
  const [predInputs, setPredInputs] = useState({})
  const [predErrors, setPredErrors] = useState({})
  const [predResult, setPredResult] = useState(null)
  const [batchFile, setBatchFile] = useState(null)
  const [batchResult, setBatchResult] = useState(null)
  const [reportUrl, setReportUrl] = useState(null)
  const pollRef = useRef(null)

  const stopPolling = useCallback(() => {
    if (pollRef.current) {
      clearInterval(pollRef.current)
      pollRef.current = null
    }
  }, [])

  const loadCompletedArtifacts = useCallback(async () => {
    const [resR, explR, schemaR] = await Promise.allSettled([
      api.getResults(id),
      api.getExplainability(id),
      api.getInputSchema(id),
    ])
    if (resR.status === 'fulfilled') setResults(resR.value.data)
    if (explR.status === 'fulfilled') setExplainability(explR.value.data)
    if (schemaR.status === 'fulfilled') setInputSchema(schemaR.value.data?.fields || schemaR.value.data?.features || [])
  }, [id])

  const load = useCallback(async () => {
    try {
      const r = await api.getExperiment(id)
      const data = r.data
      setExp(data)
      setError('')

      if (data.has_analysis && data.llm_analysis) setLlmAnalysis(data.llm_analysis)

      const dsId = data.dataset_id
      if (dsId) {
        api.profileDataset(dsId).then((pr) => setProfile(pr.data)).catch(() => {})
      }

      if (data.status === 'completed') {
        await loadCompletedArtifacts()
      }

      if (['queued', 'training', 'failed'].includes(data.status)) {
        api.getProgress(id).then((pr) => setProgress(pr.data)).catch(() => {})
      } else {
        setProgress(null)
      }
    } catch {
      setError('Could not load this experiment.')
    } finally {
      setLoading(false)
    }
  }, [id, loadCompletedArtifacts])

  useEffect(() => {
    setLoading(true)
    setResults(null)
    setExplainability(null)
    setPredResult(null)
    setBatchResult(null)
    setReportUrl(null)
    load()
    return stopPolling
  }, [load, stopPolling])

  const isActiveRun = exp?.status === 'queued' || exp?.status === 'training'

  useEffect(() => {
    stopPolling()
    if (!isActiveRun) return
    pollRef.current = setInterval(async () => {
      try {
        const [progRes, expRes] = await Promise.all([
          api.getProgress(id),
          api.getExperiment(id),
        ])
        setProgress(progRes.data)
        const next = expRes.data
        setExp(next)
        if (next.status === 'completed') {
          stopPolling()
          await loadCompletedArtifacts()
        } else if (next.status === 'failed') {
          stopPolling()
        }
      } catch {
        // Keep polling softly on transient errors
      }
    }, 2000)
    return stopPolling
  }, [id, isActiveRun, loadCompletedArtifacts, stopPolling])

  const runTrain = async () => {
    setActionLoading(true)
    setError('')
    try {
      const r = await api.trainExperiment(id, false)
      setExp((prev) => (prev ? { ...prev, status: r.data.status || 'queued', error_message: null } : prev))
      setProgress({
        experiment_id: Number(id),
        experiment_status: r.data.status || 'queued',
        source: 'none',
        progress: null,
        error_message: null,
        queue: r.data.job ? { job_status: r.data.job.status, jobs_ahead: 0 } : {},
      })
      const pr = await api.getProgress(id).catch(() => null)
      if (pr?.data) setProgress(pr.data)
    } catch (e) {
      setError(e.response?.data?.detail || 'Could not start training.')
    } finally {
      setActionLoading(false)
    }
  }

  const runAnalyze = async () => {
    setActionLoading(true)
    setError('')
    try {
      const r = await api.analyzeExperiment(id)
      setLlmAnalysis(r.data)
      await load()
    } catch (e) {
      setError(e.response?.data?.detail || 'Could not run AI analysis.')
    } finally {
      setActionLoading(false)
    }
  }

  const fillExampleInputs = () => {
    const next = {}
    for (const field of inputSchema) {
      const val = field.typical_value ?? field.options?.[0] ?? field.sample_values?.[0] ?? ''
      next[field.name] = val === null || val === undefined ? '' : String(val)
    }
    setPredInputs(next)
    setPredErrors({})
    setError('')
  }

  const runPredict = async () => {
    const fieldErrs = {}
    for (const field of inputSchema) {
      const raw = predInputs[field.name]
      if (raw === undefined || raw === null || String(raw).trim() === '') {
        fieldErrs[field.name] = 'Please enter a value.'
      } else if (field.type === 'number' && Number.isNaN(Number(raw))) {
        fieldErrs[field.name] = 'Please enter a valid number.'
      }
    }
    if (Object.keys(fieldErrs).length > 0) {
      setPredErrors(fieldErrs)
      setError('Please fill in the highlighted fields below (or click "Fill example").')
      return
    }
    setPredErrors({})
    setActionLoading(true)
    setError('')
    setPredResult(null)
    try {
      const r = await api.predict(id, predInputs)
      setPredResult(r.data)
    } catch (e) {
      setError(e.response?.data?.detail || 'Prediction failed. Check your values and try again.')
    } finally {
      setActionLoading(false)
    }
  }

  const runBatchPredict = async () => {
    if (!batchFile) return
    setActionLoading(true)
    setError('')
    setBatchResult(null)
    try {
      const r = await api.batchPredict(id, batchFile)
      setBatchResult(r.data)
    } catch (e) {
      setError(e.response?.data?.detail || 'Batch prediction failed.')
    } finally {
      setActionLoading(false)
    }
  }

  const runReport = async () => {
    setActionLoading(true)
    setError('')
    try {
      const r = await api.getReport(id)
      setReportUrl(r.data.report_url)
    } catch {
      setError('Could not generate the report.')
    } finally {
      setActionLoading(false)
    }
  }

  if (loading) return <LoadingSpinner message="Loading experiment..." />
  if (error && !exp) return <div className="page"><div className="alert alert-danger">{error}</div></div>

  const models = results?.models || []
  const completedModels = models.filter((m) => m.status === 'COMPLETED')
  const problemType = results?.problem_type || exp?.problem_type || 'classification'
  const bestRow = models.find((m) => m.is_best) || results?.best_model || null
  const isEnsembleWinner = Boolean(results?.is_ensemble_winner || results?.fusion?.is_ensemble_winner)
  const winnerDisplayName =
    results?.best_model_name ||
    exp?.best_model_name ||
    bestRow?.display_name ||
    '—'

  const primaryKey = bestRow?.holdout_primary_key || results?.primary_metric || exp?.primary_metric || ''
  const primaryLabel = METRIC_LABELS[primaryKey] || primaryKey.replaceAll('_', ' ') || 'Score'
  const bestHoldoutScore = bestRow?.holdout_primary ?? results?.best_score ?? exp?.best_score ?? null
  const bestCvScore =
    getModelCvScore(bestRow) ??
    (typeof results?.selection?.selected_model_cv_score === 'number'
      ? results.selection.selected_model_cv_score
      : null)

  const highestHoldout = completedModels.reduce((acc, m) => {
    if (typeof m.holdout_primary !== 'number') return acc
    const lowerBetter = ['rmse', 'mae', 'mse', 'mape'].includes(m.holdout_primary_key)
    if (!acc) return m
    return lowerBetter
      ? (m.holdout_primary < acc.holdout_primary ? m : acc)
      : (m.holdout_primary > acc.holdout_primary ? m : acc)
  }, null)
  const cvDiffersFromTest =
    bestRow && highestHoldout && bestRow.model_name !== highestHoldout.model_name

  const comparisonData = completedModels.map((m) => ({
    display_name: m.display_name,
    score: m.holdout_primary ?? null,
    metric_key: m.holdout_primary_key,
    model_name: m.model_name,
    is_best: Boolean(m.is_best),
  }))

  const expl = explainability || {}
  const cm = bestRow?.optimized_metrics?.confusion_matrix || []
  const cmLabels = bestRow?.optimized_metrics?.class_distribution
    ? Object.keys(bestRow.optimized_metrics.class_distribution)
    : []

  const prepSummary = results?.preprocessing_summary || {}
  const hasTextColumns = (prepSummary.text_columns?.length || 0) > 0 || (profile?.column_type_summary?.text || 0) > 0
  const droppedCols = prepSummary.dropped_columns || []

  const isLowerBetter = ['rmse', 'mae', 'mse', 'mape'].includes(primaryKey)
  const metricTooltipText =
    primaryKey === 'f1_weighted'
      ? 'Balances precision and recall from 0 to 1. Closer to 1 is better.'
      : primaryKey === 'accuracy'
      ? 'Share of test rows predicted correctly from 0 to 1. Closer to 1 is better.'
      : primaryKey === 'r2'
      ? 'Shows how well the model explains the numbers. Closer to 1 is better.'
      : isLowerBetter
      ? 'Average prediction error. Closer to 0 is better.'
      : 'Measures how well the model predicts unseen data.'

  const qualitySentence = (() => {
    if (typeof bestHoldoutScore !== 'number') return 'Final test score is not available yet.'
    if (problemType === 'classification') {
      if (bestHoldoutScore >= 0.85) return 'Strong result on the hidden test group.'
      if (bestHoldoutScore >= 0.70) return 'Good starting result on the hidden test group.'
      return 'Modest result — adding more rows or clearer columns may help.'
    }
    if (primaryKey === 'r2') {
      if (bestHoldoutScore >= 0.8) return 'Strong fit on the hidden test group.'
      if (bestHoldoutScore >= 0.5) return 'Moderate fit on the hidden test group.'
      return 'Weak fit — the numbers may be noisy or need stronger columns.'
    }
    return `Average error on the hidden test group is ${Math.abs(bestHoldoutScore).toFixed(4)} (${primaryLabel}).`
  })()

  const smallDataWarning = typeof profile?.rows === 'number' && profile.rows > 0 && profile.rows < 150
  const overfitGap =
    !isLowerBetter && typeof bestCvScore === 'number' && typeof bestHoldoutScore === 'number'
      ? bestCvScore - bestHoldoutScore
      : null
  const overfitWarning = overfitGap !== null && overfitGap > 0.08

  const isCompleted = exp?.status === 'completed'
  const isFailed = exp?.status === 'failed'
  const notStarted = !isCompleted && !isActiveRun && !isFailed

  return (
    <div className="page exp-page">
      {error && (
        <div className="alert alert-danger exp-alert">
          <span>{error}</span>
          <button type="button" className="btn btn-sm" onClick={() => setError('')}>Close</button>
        </div>
      )}

      <div className="page-header">
        <div>
          <div className="page-lead-row">
            <h1>{exp?.name || 'Experiment'}</h1>
            <Link to="/help#results" className="how-this-works-link">How this works</Link>
          </div>
          <p className="exp-subtitle">
            Target: <strong>{exp?.target_column}</strong>
            {' · '}
            <StatusBadge status={exp?.status} />
          </p>
        </div>
        <button type="button" className="btn btn-sm" onClick={load}>
          <FiRefreshCw /> Refresh
        </button>
      </div>

      {isActiveRun && (
        <TrainingProgressPanel
          payload={progress || { experiment_status: exp?.status, progress: null, queue: {} }}
        />
      )}

      {isFailed && (
        <TrainingProgressPanel
          payload={progress || { experiment_status: 'failed', error_message: exp?.error_message, progress: null, queue: {} }}
          onRetry={runTrain}
          retrying={actionLoading}
        />
      )}

      {notStarted && (
        <div className="simple-status-card">
          <h3>Ready to train</h3>
          <p>Start training to build and compare models for <strong>{exp?.target_column}</strong>.</p>
          <div className="exp-start-actions">
            <button type="button" className="btn btn-primary" onClick={runTrain} disabled={actionLoading}>
              {actionLoading ? 'Starting...' : 'Start training'}
            </button>
          </div>
          <details className="advanced-details">
            <summary>Advanced details</summary>
            <div className="advanced-details-body">
              <p>Optional AI analysis inspects your dataset before training.</p>
              <button type="button" className="btn btn-outline btn-sm" onClick={runAnalyze} disabled={actionLoading}>
                Run AI analysis
              </button>
              {llmAnalysis && (
                <div className="adv-subsection">
                  <h4>AI plan</h4>
                  <p className="muted-copy">Provider: {llmAnalysis.provider_used || 'not reported'}</p>
                  <p>{llmAnalysis.reasoning || 'Analysis ready.'}</p>
                </div>
              )}
            </div>
          </details>
        </div>
      )}

      {isCompleted && (
        <>
          <div className="exp-tabs" role="tablist" aria-label="Experiment sections">
            {TABS.map((tab) => (
              <button
                key={tab.key}
                type="button"
                role="tab"
                aria-selected={activeTab === tab.key}
                className={`exp-tab${activeTab === tab.key ? ' active' : ''}`}
                onClick={() => setActiveTab(tab.key)}
              >
                {tab.label}
              </button>
            ))}
          </div>

          {activeTab === 'results' && (
            <div className="exp-tab-panel">
              {/* 1. Best model in one plain sentence */}
              <div className="results-headline-card">
                <div className="results-headline-eyebrow">
                  {isEnsembleWinner ? '1. Best model (combined team of models)' : '1. Best model'}
                </div>
                <h2 className="results-headline-winner">{winnerDisplayName}</h2>
                <p className="results-headline-plain">
                  {winnerDisplayName} did best at predicting <strong>{exp?.target_column}</strong> using fair repeated practice checks
                  {typeof bestCvScore === 'number' ? ` (${primaryLabel} ${bestCvScore.toFixed(4)})` : ''}.
                </p>
              </div>

              {/* 2. How good it is + honest warnings */}
              <div className="results-quality-card">
                <div className="results-headline-eyebrow">
                  2. How good is it?
                  <InfoTooltip
                    label={`Explain ${primaryLabel}`}
                    title={primaryLabel}
                    text={metricTooltipText}
                  />
                </div>
                <div className="results-quality-score">
                  {typeof bestHoldoutScore === 'number' ? `${primaryLabel} ${bestHoldoutScore.toFixed(4)}` : '—'}
                </div>
                <p className="results-headline-plain">
                  {qualitySentence}
                  {typeof bestCvScore === 'number' ? (
                    <>
                      {' '}Practice check score (CV
                      <InfoTooltip
                        label="What is CV?"
                        title="Cross-validation (CV)"
                        text="Average score across repeated splits of your training data. We pick the winner using this fair score — never the hidden test group."
                        example="3 checks means your training rows were split and scored 3 times."
                      />
                      ): <strong>{bestCvScore.toFixed(4)}</strong>.
                    </>
                  ) : null}
                </p>

                {smallDataWarning && (
                  <div className="results-warning-box" role="note">
                    <strong>Small dataset warning:</strong> This file only has {profile.rows} rows. With small data, scores can jump around — try adding more examples before trusting predictions for important decisions.
                  </div>
                )}

                {overfitWarning && (
                  <div className="results-warning-box" role="note">
                    <strong>Possible overfitting warning:</strong> The practice score ({bestCvScore.toFixed(4)}) is noticeably higher than the hidden test score ({bestHoldoutScore.toFixed(4)}). That means the model may have memorized patterns instead of generalizing.
                    <br />
                    <span>
                      <strong>Why was {winnerDisplayName} still chosen?</strong> We always pick the winner using the fair practice score (cross-validation), never the hidden test score. Changing the winner based on the test score would make the final check unfair and misleading.
                    </span>
                  </div>
                )}
              </div>

              {/* 3. One simple comparison chart + selection reason */}
              {comparisonData.length > 0 && (
                <section className="exp-section">
                  <h2>3. How the models compared</h2>
                  <p className="exp-cv-note" style={{ marginTop: 0, marginBottom: 12 }}>
                    {cvDiffersFromTest
                      ? `${winnerDisplayName} was picked because it scored highest during fair cross-validation checks (CV ${bestCvScore != null ? bestCvScore.toFixed(4) : '—'}). ${highestHoldout.display_name} scored slightly higher on the final test split (${highestHoldout.holdout_primary?.toFixed(4)}), which is never used to pick the winner.`
                      : `${winnerDisplayName} is highlighted because it scored highest during fair cross-validation checks.`}
                  </p>
                  <div className="chart-container">
                    <ModelComparison models={comparisonData} metric={primaryLabel} winnerName={winnerDisplayName} />
                  </div>
                </section>
              )}

              {/* 4. Which columns mattered most (only if really computed) */}
              {expl.feature_importance?.length > 0 && (
                <section className="exp-section">
                  <h2>4. Which columns mattered most</h2>
                  <p className="muted-copy" style={{ marginTop: 0 }}>
                    These columns had the biggest effect on {winnerDisplayName}&rsquo;s predictions.
                  </p>
                  <div className="chart-container">
                    <FeatureImportance features={expl.feature_importance} method={expl.method_used} />
                  </div>
                </section>
              )}

              {/* 5. Clear next-step buttons */}
              <div className="results-cta-row">
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => setActiveTab('predict')}
                >
                  Make a prediction
                </button>
                <button
                  type="button"
                  className="btn btn-outline"
                  onClick={() => setActiveTab('report')}
                >
                  Download report
                </button>
              </div>

              {/* Advanced details: ONLY All model scores and Confusion matrix */}
              <details className="advanced-details">
                <summary>Advanced details</summary>
                <div className="advanced-details-body">
                  {completedModels.length > 0 && (
                    <div className="adv-subsection">
                      <h4>All model scores (CV vs test)</h4>
                      <div className="table-container">
                        <table>
                          <thead>
                            <tr>
                              <th>Model</th>
                              <th>CV {primaryLabel}</th>
                              <th>Test {primaryLabel}</th>
                              <th>Other test metrics</th>
                            </tr>
                          </thead>
                          <tbody>
                            {models.map((m) => {
                              const mCv = getModelCvScore(m)
                              return (
                                <tr key={m.model_name}>
                                  <td>{m.display_name}{m.is_best ? ' (Winner)' : ''}</td>
                                  <td>{typeof mCv === 'number' ? mCv.toFixed(4) : '—'}</td>
                                  <td>{typeof m.holdout_primary === 'number' ? m.holdout_primary.toFixed(4) : '—'}</td>
                                  <td>
                                    {realMetrics(m.optimized_metrics, problemType)
                                      .filter((item) => item.key !== primaryKey)
                                      .slice(0, 3)
                                      .map((item) => `${item.label}: ${item.value.toFixed(3)}`)
                                      .join(' · ') || '—'}
                                  </td>
                                </tr>
                              )
                            })}
                          </tbody>
                        </table>
                      </div>
                    </div>
                  )}

                  {cm.length > 0 && (
                    <div className="adv-subsection">
                      <h4>Confusion matrix</h4>
                      <ConfusionMatrix matrix={cm} labels={cmLabels} />
                    </div>
                  )}
                </div>
              </details>
            </div>
          )}

          {activeTab === 'predict' && (
            <div className="exp-tab-panel">
              <section className="exp-section">
                <div className="page-lead-row" style={{ marginBottom: 8 }}>
                  <h2 style={{ margin: 0 }}>Try one prediction</h2>
                  <button
                    type="button"
                    className="btn btn-outline btn-sm"
                    onClick={fillExampleInputs}
                    disabled={inputSchema.length === 0}
                  >
                    Fill example
                  </button>
                </div>
                <p className="muted-copy" style={{ marginTop: 0, marginBottom: 14 }}>
                  Enter values below to predict <strong>{exp?.target_column}</strong>. ID columns and the answer column are left out automatically.
                </p>
                {inputSchema.length === 0 ? (
                  <p className="muted-copy">Input fields are not ready yet. Try refreshing the page.</p>
                ) : (
                  <>
                    <div className="predict-grid">
                      {inputSchema.map((field) => {
                        const isSelect = Array.isArray(field.options) && field.options.length > 0
                        const isNum = field.type === 'number' || field.type === 'numeric'
                        const hintVal = field.typical_value ?? field.sample_values?.[0]
                        const fieldErr = predErrors[field.name]
                        return (
                          <div key={field.name} className="form-group">
                            <label className="form-label" htmlFor={`pred-${field.name}`}>{field.name}</label>
                            {isSelect ? (
                              <select
                                id={`pred-${field.name}`}
                                className="form-input"
                                value={predInputs[field.name] ?? ''}
                                onChange={(e) => {
                                  setPredInputs({ ...predInputs, [field.name]: e.target.value })
                                  if (predErrors[field.name]) setPredErrors({ ...predErrors, [field.name]: '' })
                                }}
                              >
                                <option value="">Choose {field.name}</option>
                                {field.options.map((opt) => (
                                  <option key={opt} value={opt}>{opt}</option>
                                ))}
                              </select>
                            ) : (
                              <input
                                id={`pred-${field.name}`}
                                className="form-input"
                                type={isNum ? 'number' : 'text'}
                                step={isNum ? 'any' : undefined}
                                placeholder={hintVal !== undefined && hintVal !== null ? String(hintVal) : ''}
                                value={predInputs[field.name] ?? ''}
                                onChange={(e) => {
                                  setPredInputs({ ...predInputs, [field.name]: e.target.value })
                                  if (predErrors[field.name]) setPredErrors({ ...predErrors, [field.name]: '' })
                                }}
                              />
                            )}
                            {hintVal !== undefined && hintVal !== null && (
                              <span className="predict-hint">Typical value: {String(hintVal)}</span>
                            )}
                            {fieldErr && <span className="predict-field-error" role="alert">{fieldErr}</span>}
                          </div>
                        )
                      })}
                    </div>
                    <button
                      type="button"
                      className="btn btn-primary"
                      onClick={runPredict}
                      disabled={actionLoading}
                    >
                      {actionLoading ? 'Predicting...' : 'Make prediction'}
                    </button>
                    {predResult && (
                      <div className="predict-plain-card" role="status" aria-live="polite">
                        <div className="predict-plain-label">
                          Target column: {exp?.target_column}
                        </div>
                        <div className="predict-plain-answer">
                          {predResult.prediction_display
                            ? predResult.prediction_display
                            : problemType === 'classification'
                            ? `Predicted class: ${String(predResult.prediction)}`
                            : String(predResult.prediction)}
                        </div>
                        <p className="predict-plain-sub">
                          {predResult.target_column_explanation
                            ? predResult.target_column_explanation
                            : problemType === 'classification'
                            ? `'${exp?.target_column}' is the category column this model predicts. Because the file does not define text meanings for this value, we show the exact label returned by ${winnerDisplayName}.`
                            : `Based on the values you entered, ${winnerDisplayName} predicts ${String(predResult.prediction)} for ${exp?.target_column}.`}
                        </p>
                        {predResult.probabilities && (
                          <div className="predict-probs" style={{ marginTop: 12 }}>
                            {Object.entries(predResult.probabilities).map(([k, v]) => (
                              <span key={k}>{k}: {(v * 100).toFixed(1)}%</span>
                            ))}
                          </div>
                        )}
                      </div>
                    )}
                  </>
                )}
              </section>

              <section className="exp-section">
                <h2>Batch prediction (CSV)</h2>
                <div className="exp-batch-row">
                  <input
                    type="file"
                    accept=".csv"
                    onChange={(e) => setBatchFile(e.target.files?.[0] || null)}
                  />
                  <button
                    type="button"
                    className="btn btn-outline"
                    onClick={runBatchPredict}
                    disabled={!batchFile || actionLoading}
                  >
                    Run batch prediction
                  </button>
                </div>
                {batchResult && (
                  <p className="batch-done-copy">
                    Done — {batchResult.count ?? batchResult.total_rows ?? 'all'} rows scored.
                    {batchResult.download_url && (
                      <>
                        {' '}
                        <a href={batchResult.download_url} download>Download results</a>
                      </>
                    )}
                  </p>
                )}
              </section>
            </div>
          )}

          {activeTab === 'report' && (
            <div className="exp-tab-panel">
              <section className="exp-section">
                <h2>Download report and files</h2>
                <div className="exp-report-actions">
                  <button type="button" className="btn btn-primary" onClick={runReport} disabled={actionLoading}>
                    Generate HTML report
                  </button>
                  <a href={api.downloadModelUrl(id)} className="btn btn-outline" download>
                    <FiDownload /> Model (.pkl)
                  </a>
                  <a href={api.downloadMetaUrl(id)} className="btn btn-outline" download>
                    <FiDownload /> Metadata (.json)
                  </a>
                </div>
                {reportUrl && (
                  <p className="report-ready-copy">
                    Report ready.{' '}
                    <a href={reportUrl} target="_blank" rel="noreferrer">Open report</a>
                  </p>
                )}
              </section>

              <section className="exp-section">
                <h2>Summary</h2>
                <div className="adv-kv-grid">
                  <div><span>Winner</span><strong>{winnerDisplayName}</strong></div>
                  <div><span>Test {primaryLabel}</span><strong>{typeof bestHoldoutScore === 'number' ? bestHoldoutScore.toFixed(4) : '—'}</strong></div>
                  <div><span>CV {primaryLabel}</span><strong>{typeof bestCvScore === 'number' ? bestCvScore.toFixed(4) : '—'}</strong></div>
                  <div><span>Type</span><strong>{problemType}</strong></div>
                  <div><span>Models trained</span><strong>{completedModels.length}</strong></div>
                  <div><span>Top features</span><strong style={{ overflowWrap: 'anywhere', wordBreak: 'break-word' }}>{expl.top_features?.slice(0, 4).join(', ') || '—'}</strong></div>
                </div>
              </section>

              {(profile || llmAnalysis) && (
                <section className="exp-section">
                  <h2>Dataset, preprocessing &amp; AI plan</h2>
                  {profile && (
                    <div className="adv-subsection">
                      <p>
                        {profile.rows} rows · {profile.columns} columns · {profile.total_missing_percentage}% missing · {profile.duplicate_percentage}% duplicates.
                      </p>
                      <p>
                        Numerical columns use median fill; categorical columns use mode fill and one-hot encoding
                        {hasTextColumns ? '; text columns use TF-IDF.' : '.'}
                      </p>
                      {droppedCols.length > 0 && (
                        <p className="muted-copy">Excluded columns: {droppedCols.join(', ')}.</p>
                      )}
                    </div>
                  )}
                  {llmAnalysis?.reasoning && (
                    <div className="adv-subsection">
                      <h4>AI plan</h4>
                      <p className="muted-copy">Provider: {llmAnalysis.provider_used || 'not reported'}</p>
                      <p>{llmAnalysis.reasoning}</p>
                    </div>
                  )}
                </section>
              )}

              {results && (
                <section className="exp-section">
                  <h2>Technical details</h2>
                  <BenchmarkEvaluationSection results={results} />
                  <PipelinePlanSection
                    planProvenance={results.pipeline_plan_provenance}
                    fallbackPlan={results.research_evaluation?.pipeline_plan}
                    exp={exp}
                  />
                  <MultiSeedBenchmarkSection />
                  <ModelFusionSection
                    ensembleCandidates={results.ensemble_candidates}
                    models={models}
                    bestModelName={results.best_model_name}
                    primaryMetric={results.primary_metric}
                  />
                  <OptunaTrials models={models} />
                </section>
              )}
            </div>
          )}
        </>
      )}
    </div>
  )
}
