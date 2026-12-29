import React, { useEffect, useState } from 'react'
import { Link, NavLink, useNavigate } from 'react-router-dom'
import { FiMenu, FiX } from 'react-icons/fi'
import '../../styles/browse.css'

const NAV_LINKS = [
  { to: '/', label: 'Home', end: true },
  { to: '/dashboard', label: 'Experiments' },
  { to: '/datasets', label: 'Datasets' },
  { to: '/assistant', label: 'Assistant' },
]

export default function Navbar({ overlay = false }) {
  const [scrolled, setScrolled] = useState(false)
  const [mobileOpen, setMobileOpen] = useState(false)
  const navigate = useNavigate()

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24)
    onScroll()
    window.addEventListener('scroll', onScroll, { passive: true })
    return () => window.removeEventListener('scroll', onScroll)
  }, [])

  const solid = scrolled || !overlay

  return (
    <header className={`site-navbar ${solid ? 'is-solid scrolled' : ''}`}>
      <div className="site-nav-left">
        <Link to="/" className="site-brand" onClick={() => setMobileOpen(false)}>
          <span className="netflix-brand-logo">AUTOML-LENS</span>
        </Link>

        <nav className="site-nav-links" aria-label="Primary navigation">
          {NAV_LINKS.map((item) => (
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
        <button
          type="button"
          className="site-nav-cta"
          onClick={() => navigate('/dashboard?new=1')}
        >
          New experiment
        </button>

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
          {NAV_LINKS.map((item) => (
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
          <Link
            to="/dashboard?new=1"
            className="site-mobile-cta"
            onClick={() => setMobileOpen(false)}
          >
            New experiment
          </Link>
        </nav>
      )}
    </header>
  )
}
