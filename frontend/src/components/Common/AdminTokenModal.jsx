import React, { useEffect, useRef, useState } from 'react'
import { clearAdminToken, getAdminToken, setAdminToken } from '../../services/api'

export default function AdminTokenModal() {
  const [open, setOpen] = useState(false)
  const [reason, setReason] = useState('')
  const [value, setValue] = useState('')
  const resolverRef = useRef(null)
  const inputRef = useRef(null)

  useEffect(() => {
    const handleRequest = (event) => {
      if (resolverRef.current) {
        resolverRef.current(null)
      }
      resolverRef.current = event.detail?.resolve || null
      setReason(event.detail?.reason || 'Enter the admin token for this browser session.')
      setValue(getAdminToken())
      setOpen(true)
    }
    window.addEventListener('automl:admin-token-required', handleRequest)
    return () => window.removeEventListener('automl:admin-token-required', handleRequest)
  }, [])

  useEffect(() => {
    if (open) {
      inputRef.current?.focus()
    }
  }, [open])

  const closeWith = (result) => {
    const resolver = resolverRef.current
    resolverRef.current = null
    setOpen(false)
    setValue('')
    if (resolver) resolver(result)
  }

  const handleSubmit = (e) => {
    e.preventDefault()
    const trimmed = value.trim()
    if (!trimmed) return
    setAdminToken(trimmed)
    closeWith(trimmed)
  }

  const handleClear = () => {
    clearAdminToken()
    setValue('')
  }

  if (!open) return null

  return (
    <div
      className="admin-token-backdrop"
      role="dialog"
      aria-modal="true"
      aria-labelledby="admin-token-title"
      onClick={(e) => {
        if (e.target === e.currentTarget) closeWith(null)
      }}
    >
      <div className="admin-token-dialog">
        <h2 id="admin-token-title" className="admin-token-title">Admin token required</h2>
        <p className="admin-token-text">{reason}</p>
        <p className="admin-token-note">
          Stored only in this browser session and cleared when you close the tab.
        </p>
        <form onSubmit={handleSubmit} className="admin-token-form">
          <label htmlFor="admin-token-input" className="admin-token-label">
            Token
          </label>
          <input
            ref={inputRef}
            id="admin-token-input"
            type="password"
            value={value}
            onChange={(e) => setValue(e.target.value)}
            placeholder="Paste ADMIN_TOKEN"
            autoComplete="off"
            className="admin-token-input"
          />
          <div className="admin-token-actions">
            <button type="button" className="admin-token-btn-secondary" onClick={handleClear}>
              Clear
            </button>
            <button type="button" className="admin-token-btn-secondary" onClick={() => closeWith(null)}>
              Cancel
            </button>
            <button type="submit" className="admin-token-btn-primary" disabled={!value.trim()}>
              Save &amp; continue
            </button>
          </div>
        </form>
      </div>
    </div>
  )
}
