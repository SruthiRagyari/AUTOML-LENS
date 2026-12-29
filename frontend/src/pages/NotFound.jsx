import React from 'react'
import { Link } from 'react-router-dom'
import '../styles/auth.css'

export default function NotFound() {
  return (
    <div className="auth-shell">
      <header className="auth-topbar">
        <Link to="/" className="auth-brand">AUTOML-LENS</Link>
      </header>
      <main className="auth-main">
        <div className="not-found-box">
          <div className="not-found-code">404</div>
          <h1 className="auth-title">Page not found</h1>
          <p className="auth-subtitle">That page does not exist or may have moved.</p>
          <Link to="/" className="btn-primary-flat">Back to Home</Link>
        </div>
      </main>
    </div>
  )
}
