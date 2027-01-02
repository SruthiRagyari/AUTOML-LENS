import React, { useState } from 'react'
import { Link } from 'react-router-dom'

const GLOSSARY = [
  { term: 'Target column', text: 'The column you want to predict. Example: Churn (Yes/No) or HousePrice (number).' },
  { term: 'Classification', text: 'Predicting a category or label. Example: Yes vs No, Spam vs Not Spam.' },
  { term: 'Regression', text: 'Predicting a number or amount. Example: salary, temperature, or price.' },
  { term: 'Cross-validation (CV)', text: 'Splitting your training rows into equal slices and testing each model several times so luck does not pick the winner.' },
  { term: 'Hidden test split', text: 'A 20% slice set aside before training begins. It is used once at the end to report an honest final score.' },
  { term: 'F1 score', text: 'Balances catching positives and avoiding false alarms, from 0 to 1. Closer to 1 is better.' },
  { term: 'Accuracy', text: 'Share of test rows predicted right, from 0 to 1. Can look high if one label is much more common than the other.' },
  { term: 'R² (R-squared)', text: 'How well a number-predicting model fits the test data. Closer to 1 is better.' },
  { term: 'RMSE / MAE', text: 'Average size of prediction errors for number tasks. Closer to 0 is better.' },
  { term: 'Overfitting', text: 'When a model memorizes your practice data and scores noticeably worse on unseen test rows.' },
]

const ERRORS = [
  { issue: 'This file is bigger than 50 MB', fix: 'Remove extra unused columns or rows, or export a smaller CSV sample, then upload again.' },
  { issue: 'Target column has only 1 unique value', fix: 'Choose a column that has at least two different answers (for example, both Yes and No).' },
  { issue: 'Every class needs at least 2 rows', fix: 'Remove or combine very rare labels that appear only once, or pick a different target column.' },
  { issue: 'Could not read this file as a valid CSV or Excel spreadsheet', fix: 'Save your file as UTF-8 .csv or .xlsx with column names in the very first row.' },
  { issue: 'Waiting in line to start (Queued)', fix: 'Training runs one job at a time to stay stable. You can refresh or come back later — your run continues on the server.' },
  { issue: 'AI unavailable, try again', fix: 'The live AI chat service could not be reached or hit a rate limit. Wait a moment and send your message again.' },
]

export default function Help() {
  const [tourResetMsg, setTourResetMsg] = useState('')

  const replayTour = () => {
    try {
      localStorage.removeItem('automl_lens_tour_dismissed')
      window.dispatchEvent(new Event('automl:show-tour'))
      setTourResetMsg('The quick tour banner is turned back on at the top of the page.')
    } catch {
      setTourResetMsg('Could not reset the tour in this browser.')
    }
  }

  return (
    <div className="help-page">
      <div className="page-lead-row" style={{ marginBottom: 8 }}>
        <h1 style={{ margin: 0, color: '#fff' }}>Help &amp; User Guide</h1>
        <button type="button" className="btn btn-outline btn-sm" onClick={replayTour}>
          Show quick tour again
        </button>
      </div>
      <p style={{ color: '#c4c4c4', marginTop: 0, marginBottom: 24 }}>
        A simple guide to uploading your spreadsheet, training models, reading results, and making predictions.
      </p>
      {tourResetMsg && (
        <div className="suggest-reason-box" role="status" style={{ marginBottom: 18 }}>
          {tourResetMsg}
        </div>
      )}

      <section className="help-section" id="overview">
        <h2>What AutoML-Lens does</h2>
        <p style={{ color: '#d6d6d6', lineHeight: 1.6, marginTop: 0 }}>
          AutoML-Lens helps you go from a spreadsheet to a working prediction model without writing code.
          Your data, experiments, trained models, reports, and saved assistant chats stay private to your account.
        </p>

        {/* Simple SVG workflow diagram */}
        <svg viewBox="0 0 820 110" width="100%" role="img" aria-label="Five step workflow from upload to prediction" style={{ maxWidth: 820, height: 'auto', marginTop: 8 }}>
          {[
            { x: 10, n: '1', t: 'Upload', s: 'CSV or Excel' },
            { x: 172, n: '2', t: 'Setup', s: 'Pick target' },
            { x: 334, n: '3', t: 'Train', s: 'Compare models' },
            { x: 496, n: '4', t: 'Results', s: 'See winner' },
            { x: 658, n: '5', t: 'Predict', s: 'Try new data' },
          ].map((b, i) => (
            <g key={b.n}>
              <rect x={b.x} y="14" width="144" height="78" rx="10" fill="#141414" stroke={i === 2 ? '#e50914' : '#3a3a3a'} strokeWidth="1.5" />
              <text x={b.x + 72} y="40" textAnchor="middle" fill="#e50914" fontSize="12" fontWeight="700">STEP {b.n}</text>
              <text x={b.x + 72} y="60" textAnchor="middle" fill="#ffffff" fontSize="15" fontWeight="700">{b.t}</text>
              <text x={b.x + 72} y="79" textAnchor="middle" fill="#b3b3b3" fontSize="12">{b.s}</text>
              {i < 4 && (
                <text x={b.x + 153} y="58" textAnchor="middle" fill="#777" fontSize="18">›</text>
              )}
            </g>
          ))}
        </svg>
      </section>

      <section className="help-section" id="upload">
        <h2>Step 1 &amp; 2: Upload your file and choose what to predict</h2>
        <div className="help-steps-grid">
          <div className="help-step-card">
            <span className="help-step-num">Upload</span>
            <p style={{ margin: 0, color: '#d0d0d0', fontSize: '0.92rem' }}>
              Go to <Link to="/datasets" style={{ color: '#fff', textDecoration: 'underline' }}>Datasets</Link> and drop a <code>.csv</code> or <code>.xlsx</code> file (up to 50 MB) with column names in the first row.
            </p>
          </div>
          <div className="help-step-card" id="setup">
            <span className="help-step-num">Setup</span>
            <p style={{ margin: 0, color: '#d0d0d0', fontSize: '0.92rem' }}>
              Experiment setup opens automatically. Confirm the suggested <strong>column to predict (target)</strong> and <strong>task type</strong>, or change them if you want.
            </p>
          </div>
          <div className="help-step-card">
            <span className="help-step-num">Train</span>
            <p style={{ margin: 0, color: '#d0d0d0', fontSize: '0.92rem' }}>
              Click <strong>Start training</strong>. The live 6-step bar shows what is happening and each model&rsquo;s real score as it finishes. You can refresh or come back later.
            </p>
          </div>
        </div>
      </section>

      <section className="help-section" id="results">
        <h2>Step 3: How to read your results</h2>
        <ul style={{ color: '#d6d6d6', lineHeight: 1.7, paddingLeft: 20, marginBottom: 0 }}>
          <li><strong>1. Best model:</strong> The winner picked using fair repeated practice checks (cross-validation) — never the hidden test split.</li>
          <li><strong>2. How good is it:</strong> Shows the hidden test score plus honest warnings if your file is small (under 150 rows) or if the model looks overfitted.</li>
          <li><strong>3. Model comparison chart:</strong> Lets you see how every model performed side by side, with the real winner highlighted.</li>
          <li><strong>4. Which columns mattered most:</strong> Shown when feature importance could be computed for the winning model.</li>
          <li><strong>Advanced details:</strong> Keeps the full score table and confusion matrix neatly tucked away until you want them.</li>
        </ul>
      </section>

      <section className="help-section" id="predict">
        <h2>Step 4: Making predictions &amp; downloading reports</h2>
        <p style={{ color: '#d6d6d6', lineHeight: 1.6, marginTop: 0 }}>
          Open the <strong>Predict</strong> tab on any completed experiment. Click <strong>Fill example</strong> to test with typical values from your dataset, or enter your own values and press <strong>Make prediction</strong>. ID columns like <code>CustomerID</code> and the answer column are left out automatically. You can also upload a CSV for batch predictions or open the <strong>Report</strong> tab to download the HTML report, saved model, or metadata.
        </p>
      </section>

      <section className="help-section" id="assistant">
        <h2>Using the AI Assistant</h2>
        <p style={{ color: '#d6d6d6', lineHeight: 1.6, marginTop: 0 }}>
          Open <Link to="/assistant" style={{ color: '#fff', textDecoration: 'underline' }}>Assistant</Link> to ask everyday questions, coding questions, live weather (via Open-Meteo), or questions about your own experiments (toggle <em>Include experiment</em> when you want it to look at one). Conversations are saved privately to your account.
        </p>
      </section>

      <section className="help-section" id="glossary">
        <h2>Simple glossary</h2>
        <div className="help-glossary-list">
          {GLOSSARY.map((g) => (
            <div key={g.term} className="help-glossary-item">
              <strong>{g.term}</strong>
              <p>{g.text}</p>
            </div>
          ))}
        </div>
      </section>

      <section className="help-section" id="errors">
        <h2>Common errors &amp; how to fix them</h2>
        <div className="help-glossary-list">
          {ERRORS.map((e) => (
            <div key={e.issue} className="help-glossary-item">
              <strong>{e.issue}</strong>
              <p>{e.fix}</p>
            </div>
          ))}
        </div>
      </section>
    </div>
  )
}
