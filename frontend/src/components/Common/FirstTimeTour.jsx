import React, { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'

const STORAGE_KEY = 'automl_lens_tour_dismissed'

const TOUR_STEPS = [
  { text: 'Welcome! Step 1: Go to Datasets and upload a CSV or Excel spreadsheet (up to 50 MB).', link: '/datasets', cta: 'Go to Datasets' },
  { text: 'Step 2: Confirm the suggested column to predict, then click Start training to watch models compete live.', link: '/dashboard', cta: 'View Experiments' },
  { text: 'Step 3: Read the plain-language winner summary, make a prediction, or open Help anytime.', link: '/help', cta: 'Open Help Guide' },
]

export default function FirstTimeTour() {
  const [visible, setVisible] = useState(false)
  const [idx, setIdx] = useState(0)

  useEffect(() => {
    try {
      if (localStorage.getItem(STORAGE_KEY) !== '1') {
        setVisible(true)
      }
    } catch {
      // Ignore storage errors
    }
    const onShow = () => {
      setIdx(0)
      setVisible(true)
    }
    window.addEventListener('automl:show-tour', onShow)
    return () => window.removeEventListener('automl:show-tour', onShow)
  }, [])

  const dismiss = () => {
    setVisible(false)
    try {
      localStorage.setItem(STORAGE_KEY, '1')
    } catch {
      // Ignore storage errors
    }
  }

  if (!visible) return null
  const step = TOUR_STEPS[idx]

  return (
    <div className="tour-banner" role="region" aria-label="Quick start tour">
      <div className="tour-banner-text">
        <strong>Quick tour ({idx + 1}/{TOUR_STEPS.length}):</strong> {step.text}
      </div>
      <div className="tour-banner-actions">
        <Link to={step.link} className="btn btn-outline btn-sm" onClick={dismiss}>
          {step.cta}
        </Link>
        {idx < TOUR_STEPS.length - 1 ? (
          <button type="button" className="btn btn-primary btn-sm" onClick={() => setIdx((i) => i + 1)}>
            Next
          </button>
        ) : (
          <button type="button" className="btn btn-primary btn-sm" onClick={dismiss}>
            Got it
          </button>
        )}
        <button type="button" className="btn btn-sm" onClick={dismiss}>
          Skip
        </button>
      </div>
    </div>
  )
}
