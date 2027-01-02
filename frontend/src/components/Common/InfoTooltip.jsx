import React, { useEffect, useRef, useState } from 'react'

/**
 * Small keyboard- and touch-friendly "?" tooltip for plain-language explanations.
 */
export default function InfoTooltip({ label = 'Explain this', title, text, example }) {
  const [open, setOpen] = useState(false)
  const wrapRef = useRef(null)

  useEffect(() => {
    if (!open) return undefined
    const onOutside = (e) => {
      if (wrapRef.current && !wrapRef.current.contains(e.target)) {
        setOpen(false)
      }
    }
    const onKey = (e) => {
      if (e.key === 'Escape') setOpen(false)
    }
    document.addEventListener('mousedown', onOutside)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onOutside)
      document.removeEventListener('keydown', onKey)
    }
  }, [open])

  return (
    <span
      className="info-tip-wrap"
      ref={wrapRef}
      onMouseEnter={() => setOpen(true)}
      onMouseLeave={() => setOpen(false)}
    >
      <button
        type="button"
        className="info-tip-btn"
        aria-label={label}
        aria-expanded={open}
        onClick={(e) => {
          e.preventDefault()
          e.stopPropagation()
          setOpen((v) => !v)
        }}
      >
        ?
      </button>
      {open && (
        <span className="info-tip-popover" role="tooltip">
          {title && <strong className="info-tip-title">{title}</strong>}
          <span className="info-tip-text">{text}</span>
          {example && <span className="info-tip-example">Example: {example}</span>}
        </span>
      )}
    </span>
  )
}
