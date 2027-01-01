import React, { useEffect, useState } from 'react'
import { api } from '../services/api'
import { useAuth } from '../context/AuthContext'
import '../styles/auth.css'

export default function Admin() {
  const { user: me } = useAuth()
  const [users, setUsers] = useState([])
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState('')

  const load = async () => {
    setLoading(true)
    setError('')
    try {
      const res = await api.adminListUsers()
      setUsers(res.data?.users || [])
    } catch (err) {
      setError(err?.response?.data?.detail || 'Could not load users.')
    } finally {
      setLoading(false)
    }
  }

  useEffect(() => {
    load()
  }, [])

  const toggleActive = async (target) => {
    try {
      await api.adminUpdateUser(target.id, { is_active: !target.is_active })
      await load()
    } catch (err) {
      setError(err?.response?.data?.detail || 'Could not update user.')
    }
  }

  return (
    <div className="page">
      <div className="page-header">
        <div>
          <h1>Admin Console</h1>
          <p>View users and usage, and disable abusive accounts. Passwords are never visible.</p>
        </div>
      </div>

      {error && <div className="auth-alert error">{error}</div>}

      <div className="card">
        {loading ? (
          <p className="prose-muted">Loading users...</p>
        ) : (
          <div className="table-wrap">
            <table className="admin-table">
              <thead>
                <tr>
                  <th>Email</th>
                  <th>Name</th>
                  <th>Status</th>
                  <th>Verified</th>
                  <th>Datasets</th>
                  <th>Experiments</th>
                  <th>Storage</th>
                  <th>Trains / Chats today</th>
                  <th>Action</th>
                </tr>
              </thead>
              <tbody>
                {users.map((u) => (
                  <tr key={u.id}>
                    <td>{u.email}{u.is_admin ? ' (Admin)' : ''}</td>
                    <td>{u.display_name}</td>
                    <td>
                      <span className={`status-pill ${u.is_active ? 'active' : 'disabled'}`}>
                        {u.is_active ? 'Active' : 'Disabled'}
                      </span>
                    </td>
                    <td>{u.email_verified ? 'Yes' : 'No'}</td>
                    <td>{u.datasets_count ?? 0}</td>
                    <td>{u.experiments_count ?? 0}</td>
                    <td>{u.usage?.storage_used_mb ?? 0} MB</td>
                    <td>{u.usage?.trains_today ?? 0} / {u.usage?.chats_today ?? 0}</td>
                    <td>
                      {u.id === me?.id ? (
                        <span className="prose-muted">You</span>
                      ) : (
                        <button
                          type="button"
                          className="auth-btn-secondary"
                          onClick={() => toggleActive(u)}
                        >
                          {u.is_active ? 'Disable' : 'Enable'}
                        </button>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </div>
    </div>
  )
}
