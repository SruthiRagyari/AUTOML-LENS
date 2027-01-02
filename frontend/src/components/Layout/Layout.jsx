import React from 'react'
import { Link, Outlet } from 'react-router-dom'
import Navbar from './Navbar'
import FloatingAssistant from '../Common/FloatingAssistant'
import FirstTimeTour from '../Common/FirstTimeTour'

export default function Layout() {
  return (
    <div className="app-container">
      <Navbar />
      <FirstTimeTour />
      <main className="main-viewport">
        <Outlet />
      </main>
      <FloatingAssistant />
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
    </div>
  )
}
