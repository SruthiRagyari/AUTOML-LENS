import React from 'react'
import { Link } from 'react-router-dom'
import '../styles/auth.css'

export default function Welcome() {
  return (
    <div className="auth-shell">
      <header className="auth-topbar">
        <Link to="/welcome" className="auth-brand">AUTOML-LENS</Link>
        <nav className="auth-topbar-links" aria-label="Account navigation">
          <Link to="/login" className="auth-btn-secondary">Sign in</Link>
          <Link to="/register" className="btn-primary-flat">Create account</Link>
        </nav>
      </header>

      <main className="welcome-hero">
        <p className="welcome-eyebrow">AutoML-Lens</p>
        <h1 className="welcome-title">Build, compare, and explain ML models from your own data</h1>
        <p className="welcome-desc">
          Upload a CSV or Excel file to profile columns, run cross-validated model training in the background,
          inspect feature importance, make predictions, and chat with an AI assistant about your own experiments.
          Every account is private.
        </p>

        <div className="welcome-actions">
          <Link to="/register" className="btn-primary-flat">Create free account</Link>
          <Link to="/login" className="auth-btn-secondary">Sign in</Link>
        </div>

        <section className="onboarding-steps" aria-label="How it works">
          <div className="onboarding-step">
            <div className="onboarding-step-num">STEP 1</div>
            <h2 className="onboarding-step-title">Upload data</h2>
            <p className="onboarding-step-text">Add a private CSV or Excel file and inspect missing values and types.</p>
          </div>
          <div className="onboarding-step">
            <div className="onboarding-step-num">STEP 2</div>
            <h2 className="onboarding-step-title">Choose target</h2>
            <p className="onboarding-step-text">Pick the column to predict and review suitability warnings before training.</p>
          </div>
          <div className="onboarding-step">
            <div className="onboarding-step-num">STEP 3</div>
            <h2 className="onboarding-step-title">Train models</h2>
            <p className="onboarding-step-text">Training runs in a background queue so you can keep browsing or refresh safely.</p>
          </div>
          <div className="onboarding-step">
            <div className="onboarding-step-num">STEP 4</div>
            <h2 className="onboarding-step-title">Predict &amp; report</h2>
            <p className="onboarding-step-text">Download your model, generate reports, run predictions, and ask the assistant.</p>
          </div>
        </section>
      </main>

      <footer className="browse-footer">
        <span className="browse-footer-brand">AUTOML-LENS</span>
        <nav className="browse-footer-links" aria-label="Footer links">
          <Link to="/privacy">Privacy</Link>
          <Link to="/login">Sign in</Link>
          <Link to="/register">Create account</Link>
        </nav>
      </footer>
    </div>
  )
}
