import React from 'react'
import { Link } from 'react-router-dom'
import '../styles/auth.css'

export default function Privacy() {
  return (
    <div className="auth-shell">
      <header className="auth-topbar">
        <Link to="/welcome" className="auth-brand">AUTOML-LENS</Link>
        <nav className="auth-topbar-links">
          <Link to="/" className="auth-btn-secondary">Back</Link>
        </nav>
      </header>
      <main className="page" style={{ maxWidth: 820 }}>
        <h1>Privacy Policy</h1>
        <div className="card section-card-spaced">
          <h2>What we store</h2>
          <p className="prose-muted">
            When you create an account, we store your email address, display name, and a salted password hash (never your plain password).
            We also store the datasets you upload, experiments, trained models, predictions, reports, and AI chat history tied to your account.
          </p>
        </div>
        <div className="card section-card-spaced">
          <h2>Private by default</h2>
          <p className="prose-muted">
            Every dataset, experiment, model, prediction, report, and chat conversation belongs strictly to your account.
            Other users cannot view, predict with, download, or ask the AI assistant about your data.
          </p>
        </div>
        <div className="card section-card-spaced">
          <h2>Cookies &amp; AI requests</h2>
          <p className="prose-muted">
            We use one HttpOnly session cookie to keep you signed in and one CSRF cookie to protect form submissions.
            When you send a message to the AI assistant, your message (and optional summary of your selected experiment) is sent to the configured AI provider.
          </p>
        </div>
        <div className="card section-card-spaced">
          <h2>Deleting your data</h2>
          <p className="prose-muted">
            You can delete individual datasets, experiments, or conversations at any time. Deleting your account from your Profile page permanently removes all database records and stored files owned by you.
          </p>
        </div>
      </main>
    </div>
  )
}
