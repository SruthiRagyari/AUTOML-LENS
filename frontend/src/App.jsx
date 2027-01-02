import React, { useEffect } from 'react'
import { BrowserRouter, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { AuthProvider, useAuth } from './context/AuthContext'
import { ChatProvider } from './context/ChatContext'
import Layout from './components/Layout/Layout'
import Landing from './pages/Landing'
import Welcome from './pages/Welcome'
import { ForgotPassword, Login, Register, ResetPassword, VerifyEmail } from './pages/AuthPages'
import Profile from './pages/Profile'
import Admin from './pages/Admin'
import Privacy from './pages/Privacy'
import NotFound from './pages/NotFound'
import Dashboard from './pages/Dashboard'
import Datasets from './pages/Datasets'
import Models from './pages/Models'
import Predictions from './pages/Predictions'
import Reports from './pages/Reports'
import Assistant from './pages/Assistant'
import Experiment from './pages/Experiment'
import History from './pages/History'
import Methodology from './pages/Methodology'
import About from './pages/About'
import Help from './pages/Help'

function ScrollToTop() {
  const { pathname, hash } = useLocation()
  useEffect(() => {
    if (hash) {
      const target = document.getElementById(hash.slice(1))
      if (target) {
        target.scrollIntoView({ behavior: 'auto', block: 'start' })
        return
      }
    }
    window.scrollTo({ top: 0, left: 0, behavior: 'auto' })
  }, [pathname, hash])
  return null
}

function FullPageLoader() {
  return (
    <div style={{ minHeight: '100vh', background: '#141414', color: '#a3a3a3', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
      Loading...
    </div>
  )
}

function RequireAuth({ children }) {
  const { isAuthenticated, loading } = useAuth()
  if (loading) return <FullPageLoader />
  if (!isAuthenticated) return <Navigate to="/welcome" replace />
  return children
}

function RequireAdmin({ children }) {
  const { isAuthenticated, isAdmin, loading } = useAuth()
  if (loading) return <FullPageLoader />
  if (!isAuthenticated) return <Navigate to="/welcome" replace />
  if (!isAdmin) return <Navigate to="/" replace />
  return children
}

function GuestOnly({ children }) {
  const { isAuthenticated, loading } = useAuth()
  if (loading) return <FullPageLoader />
  if (isAuthenticated) return <Navigate to="/" replace />
  return children
}

export default function App() {
  return (
    <BrowserRouter>
      <ScrollToTop />
      <AuthProvider>
        <ChatProvider>
          <Routes>
            {/* Public pages visible when logged out */}
            <Route path="/welcome" element={<GuestOnly><Welcome /></GuestOnly>} />
            <Route path="/login" element={<GuestOnly><Login /></GuestOnly>} />
            <Route path="/register" element={<GuestOnly><Register /></GuestOnly>} />
            <Route path="/forgot-password" element={<ForgotPassword />} />
            <Route path="/reset-password" element={<ResetPassword />} />
            <Route path="/verify-email" element={<VerifyEmail />} />
            <Route path="/privacy" element={<Privacy />} />

            {/* Private workspace (requires signed-in user) */}
            <Route path="/" element={<RequireAuth><Landing /></RequireAuth>} />
            <Route element={<RequireAuth><Layout /></RequireAuth>}>
              <Route path="/dashboard" element={<Dashboard />} />
              <Route path="/experiments" element={<Dashboard />} />
              <Route path="/datasets" element={<Datasets />} />
              <Route path="/models" element={<Models />} />
              <Route path="/predictions" element={<Predictions />} />
              <Route path="/reports" element={<Reports />} />
              <Route path="/assistant" element={<Assistant />} />
              <Route path="/experiment/:id" element={<Experiment />} />
              <Route path="/history" element={<History />} />
              <Route path="/methodology" element={<Methodology />} />
              <Route path="/about" element={<About />} />
              <Route path="/help" element={<Help />} />
              <Route path="/profile" element={<Profile />} />
              <Route path="/admin" element={<RequireAdmin><Admin /></RequireAdmin>} />
            </Route>

            {/* 404 */}
            <Route path="*" element={<NotFound />} />
          </Routes>
        </ChatProvider>
      </AuthProvider>
    </BrowserRouter>
  )
}
