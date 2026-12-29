import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import { api, setCsrfToken } from '../services/api'

const AuthContext = createContext(null)

export function AuthProvider({ children }) {
  const [user, setUser] = useState(null)
  const [loading, setLoading] = useState(true)
  const [emailConfigured, setEmailConfigured] = useState(false)

  const refresh = useCallback(async () => {
    try {
      const res = await api.authStatus()
      const data = res.data || {}
      setEmailConfigured(Boolean(data.email_configured))
      if (data.authenticated && data.user) {
        setCsrfToken(data.csrf_token || '')
        setUser(data.user)
      } else {
        setCsrfToken('')
        setUser(null)
      }
    } catch {
      setUser(null)
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    refresh()
  }, [refresh])

  useEffect(() => {
    const onUnauth = () => {
      setCsrfToken('')
      setUser(null)
    }
    window.addEventListener('automl:unauthorized', onUnauth)
    return () => window.removeEventListener('automl:unauthorized', onUnauth)
  }, [])

  const login = useCallback(async (email, password) => {
    const res = await api.login({ email, password })
    setCsrfToken(res.data?.csrf_token || '')
    setUser(res.data?.user || null)
    return res.data
  }, [])

  const register = useCallback(async (email, password, displayName) => {
    const res = await api.register({ email, password, display_name: displayName })
    setCsrfToken(res.data?.csrf_token || '')
    setUser(res.data?.user || null)
    return res.data
  }, [])

  const logout = useCallback(async () => {
    try {
      await api.logout()
    } catch {
      // Ignore network error on logout
    }
    setCsrfToken('')
    setUser(null)
  }, [])

  const value = useMemo(
    () => ({
      user,
      loading,
      emailConfigured,
      isAuthenticated: Boolean(user),
      isAdmin: Boolean(user?.is_admin),
      refresh,
      login,
      register,
      logout,
      setUser,
    }),
    [user, loading, emailConfigured, refresh, login, register, logout]
  )

  return <AuthContext.Provider value={value}>{children}</AuthContext.Provider>
}

export function useAuth() {
  const ctx = useContext(AuthContext)
  if (!ctx) throw new Error('useAuth must be used inside AuthProvider')
  return ctx
}
