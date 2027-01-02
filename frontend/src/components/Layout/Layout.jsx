import React from 'react'
import { Link, Outlet, useLocation } from 'react-router-dom'
import Navbar from './Navbar'
import FloatingAssistant from '../Common/FloatingAssistant'
import FirstTimeTour from '../Common/FirstTimeTour'

export default function Layout() {
  const location = useLocation()
  const isAssistant = location.pathname === '/assistant'
  return (
    <div className={`app-container ${isAssistant ? 'is-assistant-route' : ''}`}>
      <Navbar />
      <FirstTimeTour />
      <main className={`main-viewport ${isAssistant ? 'is-assistant-route' : ''}`}>
        <Outlet />
      </main>
      <FloatingAssistant />
      {!isAssistant && (
      <footer className="netflix-footer">
        <div className="footer-content">
          <div className="footer-left">
            <span className="footer-logo">AUTOML-LENS</span>
            <p>LLM-Guided Structured AutoML Platform with Explainable AI &amp; Reproducible Benchmarks.</p>
            <nav className="footer-links-inline" aria-label="Secondary navigation">
              <Link to="/models">Models</Link>
              <Link to="/predictions">Predictions</Link>
              <Link to="/reports">Reports</Link>
              <Link to="/history">History</Link>
              <Link to="/methodology">Methodology</Link>
              <Link to="/about">About</Link>
            </nav>
          </div>
        </div>
      </footer>
      )}
    </div>
  )
}
