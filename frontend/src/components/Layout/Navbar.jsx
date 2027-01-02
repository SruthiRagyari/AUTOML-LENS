import React, { useEffect, useState } from 'react'
import { Link, NavLink, useNavigate } from 'react-router-dom'
import { FiMenu, FiX } from 'react-icons/fi'
import { useAuth } from '../../context/AuthContext'
import '../../styles/browse.css'
import '../../styles/auth.css'

const BASE_LINKS = [
  { to: '/', label: 'Home', end: true },
  { to: '/dashboard', label: 'Experiments' },
  { to: '/datasets', label: 'Datasets' },
  { to: '/assistant', label: 'Assistant' },
  { to: '/help', label: 'Help' },
]

export default function Navbar({ overlay = false }) {
  const { user, isAdmin, logout } = useAuth()
  const [scrolled, setScrolled] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const navigate = useNavigate()

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  const links = isAdmin ? [...BASE_LINKS, { to: '/admin', label: 'Admin' }] : BASE_LINKS
  const solid = scrolled || !overlay

  const handleSignOut = async () => {
    setMobileOpen(false)
    await logout()
    navigate('/welcome', { replace: true })
  }

  return (
    <header className={`site-navbar ${solid ? 'is-solid scrolled' : ''}`}>
      <div className="site-nav-left">
        <Link to="/" className="site-brand" onClick={() => setMobileOpen(false)}>
          <span className="netflix-brand-logo">AUTOML-LENS</span>
        </Link>

        <nav className="site-nav-links" aria-label="Primary navigation">
          {links.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) => `site-nav-link ${isActive ? 'active' : ''}`}
            >
              {item.label}
            </NavLink>
          ))}
        </nav>
      </div>

      <div className="site-nav-right">
        <div className="site-user-menu">
          <Link to="/profile" className="site-nav-cta">
            {user?.display_name || 'Profile'}
          </Link>
          <button type="button" className="site-nav-signout" onClick={handleSignOut}>
            Sign out
          </button>
        </div>

        <button
          type="button"
          className="site-mobile-toggle"
          onClick={() => setMobileOpen((prev) => !prev)}
          aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
          aria-expanded={mobileOpen}
        >
          {mobileOpen ? <FiX /> : <FiMenu />}
        </button>
      </div>

      {mobileOpen && (
        <nav className="site-mobile-drawer" aria-label="Mobile navigation">
          {links.map((item) => (
            <NavLink
              key={item.to}
              to={item.to}
              end={item.end}
              className={({ isActive }) => `site-mobile-link ${isActive ? 'active' : ''}`}
              onClick={() => setMobileOpen(false)}
            >
              {item.label}
            </NavLink>
          ))}
          <NavLink to="/profile" className="site-mobile-link" onClick={() => setMobileOpen(false)}>
            Profile
          </NavLink>
          <button type="button" className="site-mobile-cta" onClick={handleSignOut} style={{ border: 'none' }}>
            Sign out
          </button>
        </nav>
      )}
    </header>
  )
}
