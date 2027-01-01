import React, { useEffect, useState } from 'react'
import { Link, useNavigate, useSearchParams } from 'react-router-dom'
import { api } from '../services/api'
import { useAuth } from '../context/AuthContext'
import '../styles/auth.css'

function AuthShell({ children }) {
  return (
    <div className="auth-shell">
      <header className="auth-topbar">
        <Link to="/welcome" className="auth-brand">AUTOML-LENS</Link>
        <nav className="auth-topbar-links" aria-label="Account navigation">
          <Link to="/privacy" className="site-nav-link">Privacy</Link>
        </nav>
      </header>
      <main className="auth-main">{children}</main>
    </div>
  )
}

function extractError(err) {
  return err?.response?.data?.detail || 'Something went wrong. Please try again.'
}

export function Login() {
  const { login, emailConfigured } = useAuth()
  const navigate = useNavigate()
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setBusy(true)
    try {
      await login(email, password)
      navigate('/', { replace: true })
    } catch (err) {
      setError(extractError(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <AuthShell>
      <div className="auth-card">
        <h1 className="auth-title">Sign in</h1>
        <p className="auth-subtitle">Open your private AutoML-Lens workspace.</p>
        {error && <div className="auth-alert error" role="alert">{error}</div>}
        <form onSubmit={handleSubmit} className="auth-form">
          <div className="auth-field">
            <label htmlFor="login-email">Email</label>
            <input
              id="login-email"
              className="auth-input"
              type="email"
              autoComplete="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </div>
          <div className="auth-field">
            <label htmlFor="login-password">Password</label>
            <input
              id="login-password"
              className="auth-input"
              type="password"
              autoComplete="current-password"
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </div>
          <button type="submit" className="auth-btn" disabled={busy}>
            {busy ? 'Signing in...' : 'Sign in'}
          </button>
        </form>
        <div className="auth-footer-links">
          {emailConfigured && <Link to="/forgot-password">Forgot password?</Link>}
          <span>New here? <Link to="/register">Create an account</Link></span>
        </div>
      </div>
    </AuthShell>
  )
}

export function Register() {
  const { register } = useAuth()
  const navigate = useNavigate()
  const [displayName, setDisplayName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [confirm, setConfirm] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    if (password.length < 8) {
      setError('Password must be at least 8 characters long.')
      return
    }
    if (password !== confirm) {
      setError('Passwords do not match.')
      return
    }
    setBusy(true)
    try {
      await register(email, password, displayName)
      navigate('/', { replace: true })
    } catch (err) {
      setError(extractError(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <AuthShell>
      <div className="auth-card">
        <h1 className="auth-title">Create account</h1>
        <p className="auth-subtitle">Your datasets, experiments, and chats stay private to your account.</p>
        {error && <div className="auth-alert error" role="alert">{error}</div>}
        <form onSubmit={handleSubmit} className="auth-form">
          <div className="auth-field">
            <label htmlFor="reg-name">Name</label>
            <input
              id="reg-name"
              className="auth-input"
              type="text"
              autoComplete="name"
              maxLength={120}
              value={displayName}
              onChange={(e) => setDisplayName(e.target.value)}
            />
          </div>
          <div className="auth-field">
            <label htmlFor="reg-email">Email</label>
            <input
              id="reg-email"
              className="auth-input"
              type="email"
              autoComplete="email"
              required
              value={email}
              onChange={(e) => setEmail(e.target.value)}
            />
          </div>
          <div className="auth-field">
            <label htmlFor="reg-password">Password (at least 8 characters)</label>
            <input
              id="reg-password"
              className="auth-input"
              type="password"
              autoComplete="new-password"
              required
              minLength={8}
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </div>
          <div className="auth-field">
            <label htmlFor="reg-confirm">Confirm password</label>
            <input
              id="reg-confirm"
              className="auth-input"
              type="password"
              autoComplete="new-password"
              required
              value={confirm}
              onChange={(e) => setConfirm(e.target.value)}
            />
          </div>
          <button type="submit" className="auth-btn" disabled={busy}>
            {busy ? 'Creating account...' : 'Create account'}
          </button>
        </form>
        <div className="auth-footer-links">
          <span>Already have an account? <Link to="/login">Sign in</Link></span>
          <Link to="/privacy">Privacy policy</Link>
        </div>
      </div>
    </AuthShell>
  )
}

export function ForgotPassword() {
  const { emailConfigured } = useAuth()
  const [email, setEmail] = useState('')
  const [status, setStatus] = useState(null)
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setStatus(null)
    setBusy(true)
    try {
      const res = await api.forgotPassword({ email })
      setStatus(res.data)
    } catch (err) {
      setError(extractError(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <AuthShell>
      <div className="auth-card">
        <h1 className="auth-title">Forgot password</h1>
        {!emailConfigured ? (
          <div className="auth-alert info">
            Password reset by email is currently unavailable on this server. Contact the site administrator for help.
          </div>
        ) : (
          <>
            <p className="auth-subtitle">Enter your email and we will send you a password reset link.</p>
            {error && <div className="auth-alert error" role="alert">{error}</div>}
            {status && (
              <div className={`auth-alert ${status.email_sent ? 'success' : 'info'}`} role="status">
                {status.message}
              </div>
            )}
            <form onSubmit={handleSubmit} className="auth-form">
              <div className="auth-field">
                <label htmlFor="fp-email">Email</label>
                <input
                  id="fp-email"
                  className="auth-input"
                  type="email"
                  required
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </div>
              <button type="submit" className="auth-btn" disabled={busy}>
                {busy ? 'Sending...' : 'Send reset link'}
              </button>
            </form>
          </>
        )}
        <div className="auth-footer-links">
          <Link to="/login">Back to sign in</Link>
        </div>
      </div>
    </AuthShell>
  )
}

export function ResetPassword() {
  const [params] = useSearchParams()
  const token = params.get('token') || ''
  const [password, setPassword] = useState('')
  const [confirm, setConfirm] = useState('')
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [busy, setBusy] = useState(false)

  const handleSubmit = async (e) => {
    e.preventDefault()
    setError('')
    setMessage('')
    if (!token) {
      setError('Missing reset token. Open the link from your email again.')
      return
    }
    if (password.length < 8) {
      setError('Password must be at least 8 characters long.')
      return
    }
    if (password !== confirm) {
      setError('Passwords do not match.')
      return
    }
    setBusy(true)
    try {
      const res = await api.resetPassword({ token, new_password: password })
      setMessage(res.data?.message || 'Password reset.')
    } catch (err) {
      setError(extractError(err))
    } finally {
      setBusy(false)
    }
  }

  return (
    <AuthShell>
      <div className="auth-card">
        <h1 className="auth-title">Reset password</h1>
        <p className="auth-subtitle">Choose a new password for your account.</p>
        {error && <div className="auth-alert error" role="alert">{error}</div>}
        {message && <div className="auth-alert success" role="status">{message}</div>}
        <form onSubmit={handleSubmit} className="auth-form">
          <div className="auth-field">
            <label htmlFor="rp-password">New password</label>
            <input
              id="rp-password"
              className="auth-input"
              type="password"
              minLength={8}
              required
              value={password}
              onChange={(e) => setPassword(e.target.value)}
            />
          </div>
          <div className="auth-field">
            <label htmlFor="rp-confirm">Confirm new password</label>
            <input
              id="rp-confirm"
              className="auth-input"
              type="password"
              required
              value={confirm}
              onChange={(e) => setConfirm(e.target.value)}
            />
          </div>
          <button type="submit" className="auth-btn" disabled={busy}>
            {busy ? 'Saving...' : 'Reset password'}
          </button>
        </form>
        <div className="auth-footer-links">
          <Link to="/login">Go to sign in</Link>
        </div>
      </div>
    </AuthShell>
  )
}

export function VerifyEmail() {
  const [params] = useSearchParams()
  const token = params.get('token') || ''
  const [state, setState] = useState({ status: 'loading', message: 'Verifying your email...' })

  useEffect(() => {
    if (!token) {
      setState({ status: 'error', message: 'Missing verification token.' })
      return
    }
    api
      .verifyEmail({ token })
      .then((res) => setState({ status: 'success', message: res.data?.message || 'Email verified.' }))
      .catch((err) => setState({ status: 'error', message: extractError(err) }))
  }, [token])

  return (
    <AuthShell>
      <div className="auth-card">
        <h1 className="auth-title">Email verification</h1>
        <div className={`auth-alert ${state.status === 'success' ? 'success' : state.status === 'error' ? 'error' : 'info'}`}>
          {state.message}
        </div>
        <div className="auth-footer-links">
          <Link to="/">Go to Home</Link>
          <Link to="/login">Sign in</Link>
        </div>
      </div>
    </AuthShell>
  )
}
