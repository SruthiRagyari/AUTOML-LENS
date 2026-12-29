import React, { useState } from 'react'
import { useNavigate } from 'react-router-dom'
import { api } from '../services/api'
import { useAuth } from '../context/AuthContext'
import '../styles/auth.css'

export default function Profile() {
  const { user, emailConfigured, refresh, logout } = useAuth()
  const navigate = useNavigate()

  const [displayName, setDisplayName] = useState(user?.display_name || '')
  const [profileMsg, setProfileMsg] = useState('')
  const [profileErr, setProfileErr] = useState('')

  const [currentPassword, setCurrentPassword] = useState('')
  const [newPassword, setNewPassword] = useState('')
  const [confirmPassword, setConfirmPassword] = useState('')
  const [pwMsg, setPwMsg] = useState('')
  const [pwErr, setPwErr] = useState('')

  const [deletePassword, setDeletePassword] = useState('')
  const [deleteErr, setDeleteErr] = useState('')
  const [verifyMsg, setVerifyMsg] = useState('')

  if (!user) return null

  const usage = user.usage || {}
  const limits = user.limits || {}
  const storagePct = limits.storage_quota_mb
    ? Math.min(100, Math.round(((usage.storage_used_mb || 0) / limits.storage_quota_mb) * 100))
    : 0

  const handleSaveProfile = async (e) => {
    e.preventDefault()
    setProfileMsg('')
    setProfileErr('')
    try {
      await api.updateProfile({ display_name: displayName })
      await refresh()
      setProfileMsg('Profile saved.')
    } catch (err) {
      setProfileErr(err?.response?.data?.detail || 'Could not update profile.')
    }
  }

  const handleResendVerification = async () => {
    setVerifyMsg('')
    try {
      const res = await api.resendVerification()
      setVerifyMsg(res.data?.message || 'Done.')
    } catch (err) {
      setVerifyMsg(err?.response?.data?.detail || 'Could not send email.')
    }
  }

  const handleChangePassword = async (e) => {
    e.preventDefault()
    setPwMsg('')
    setPwErr('')
    if (newPassword !== confirmPassword) {
      setPwErr('New passwords do not match.')
      return
    }
    try {
      await api.changePassword({ current_password: currentPassword, new_password: newPassword })
      await refresh()
      setCurrentPassword('')
      setNewPassword('')
      setConfirmPassword('')
      setPwMsg('Password changed.')
    } catch (err) {
      setPwErr(err?.response?.data?.detail || 'Could not change password.')
    }
  }

  const handleDeleteAccount = async (e) => {
    e.preventDefault()
    setDeleteErr('')
    if (!window.confirm('Delete your account and all your datasets, experiments, models, reports, and chats? This cannot be undone.')) {
      return
    }
    try {
      await api.deleteAccount(deletePassword)
      await logout()
      navigate('/welcome', { replace: true })
    } catch (err) {
      setDeleteErr(err?.response?.data?.detail || 'Could not delete account.')
    }
  }

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Profile &amp; Account</h1>
          <p>{user.email}</p>
        </div>
        <button type="button" className="auth-btn-secondary" onClick={() => logout().then(() => navigate('/welcome'))}>
          Sign out
        </button>
      </div>

      <div className="responsive-grid-2">
        <div className="card section-card-spaced">
          <h2>Account details</h2>
          {profileErr && <div className="auth-alert error">{profileErr}</div>}
          {profileMsg && <div className="auth-alert success">{profileMsg}</div>}
          <form onSubmit={handleSaveProfile} className="auth-form">
            <div className="auth-field">
              <label htmlFor="prof-name">Display name</label>
              <input
                id="prof-name"
                className="auth-input"
                type="text"
                required
                value={displayName}
                onChange={(e) => setDisplayName(e.target.value)}
              />
            </div>
            <div className="auth-field">
              <label>Email verification</label>
              <div>
                <span className={`status-pill ${user.email_verified ? 'active' : 'disabled'}`}>
                  {user.email_verified ? 'Verified' : 'Not verified'}
                </span>
                {!user.email_verified && (
                  <button
                    type="button"
                    className="auth-btn-secondary"
                    style={{ marginLeft: 10 }}
                    onClick={handleResendVerification}
                  >
                    Resend link
                  </button>
                )}
              </div>
              {!emailConfigured && !user.email_verified && (
                <p className="prose-muted" style={{ fontSize: '0.8rem', marginTop: 4 }}>
                  Email sending is not configured on this server yet.
                </p>
              )}
              {verifyMsg && <p className="prose-muted" style={{ fontSize: '0.82rem', marginTop: 4 }}>{verifyMsg}</p>}
            </div>
            <button type="submit" className="btn-primary-flat">Save profile</button>
          </form>
        </div>

        <div className="card section-card-spaced">
          <h2>Usage &amp; limits</h2>
          <div style={{ marginBottom: 14 }}>
            <div className="prose-muted">
              Storage: <strong>{usage.storage_used_mb ?? 0} MB</strong> / {limits.storage_quota_mb ?? 250} MB
            </div>
            <div className="quota-bar-track">
              <div className="quota-bar-fill" style={{ width: `${storagePct}%` }} />
            </div>
          </div>
          <p className="prose-muted">Max file size: <strong>{limits.max_file_size_mb ?? 50} MB</strong></p>
          <p className="prose-muted">Training runs today: <strong>{usage.trains_today ?? 0}</strong> / {limits.daily_train_limit ?? 20}</p>
          <p className="prose-muted">Chat messages today: <strong>{usage.chats_today ?? 0}</strong> / {limits.daily_chat_limit ?? 100}</p>
          <p className="prose-muted">Predictions today: <strong>{usage.predicts_today ?? 0}</strong> / {limits.daily_predict_limit ?? 500}</p>
        </div>
      </div>

      <div className="responsive-grid-2">
        <div className="card section-card-spaced">
          <h2>Change password</h2>
          {pwErr && <div className="auth-alert error">{pwErr}</div>}
          {pwMsg && <div className="auth-alert success">{pwMsg}</div>}
          <form onSubmit={handleChangePassword} className="auth-form">
            <div className="auth-field">
              <label htmlFor="cp-current">Current password</label>
              <input
                id="cp-current"
                className="auth-input"
                type="password"
                required
                value={currentPassword}
                onChange={(e) => setCurrentPassword(e.target.value)}
              />
            </div>
            <div className="auth-field">
              <label htmlFor="cp-new">New password</label>
              <input
                id="cp-new"
                className="auth-input"
                type="password"
                minLength={8}
                required
                value={newPassword}
                onChange={(e) => setNewPassword(e.target.value)}
              />
            </div>
            <div className="auth-field">
              <label htmlFor="cp-confirm">Confirm new password</label>
              <input
                id="cp-confirm"
                className="auth-input"
                type="password"
                required
                value={confirmPassword}
                onChange={(e) => setConfirmPassword(e.target.value)}
              />
            </div>
            <button type="submit" className="btn-primary-flat">Change password</button>
          </form>
        </div>

        <div className="card section-card-spaced danger-zone">
          <h2>Delete account</h2>
          <p className="prose-muted" style={{ marginBottom: 14 }}>
            Permanently deletes your account, uploaded datasets, experiments, trained models, reports, and chat history.
          </p>
          {deleteErr && <div className="auth-alert error">{deleteErr}</div>}
          <form onSubmit={handleDeleteAccount} className="auth-form">
            <div className="auth-field">
              <label htmlFor="del-pw">Confirm password</label>
              <input
                id="del-pw"
                className="auth-input"
                type="password"
                required
                value={deletePassword}
                onChange={(e) => setDeletePassword(e.target.value)}
              />
            </div>
            <button type="submit" className="auth-btn">Delete account forever</button>
          </form>
        </div>
      </div>
    </div>
  )
}
