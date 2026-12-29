import React, { useEffect, useRef, useState } from 'react'
import { Link, useLocation, useMatch } from 'react-router-dom'
import {
  FiCheck,
  FiCopy,
  FiExternalLink,
  FiMessageSquare,
  FiPlus,
  FiSend,
  FiSquare,
  FiX,
} from 'react-icons/fi'
import ReactMarkdown from 'react-markdown'
import { useChat } from '../../context/ChatContext'
import CodeBlock from './CodeBlock'

export default function FloatingAssistant() {
  const location = useLocation()
  const expMatch = useMatch('/experiment/:id')
  const routeExpId = expMatch?.params?.id || ''

  const {
    activeConversation,
    streaming,
    useExperimentContext,
    setUseExperimentContext,
    selectedExperimentId,
    setSelectedExperimentId,
    newConversation,
    sendMessage,
    stopStreaming,
  } = useChat()

  const [isOpen, setIsOpen] = useState(false)
  const [input, setInput] = useState('')
  const [copiedId, setCopiedId] = useState(null)
  const messagesEndRef = useRef(null)

  const messages = activeConversation?.messages || []

  useEffect(() => {
    if (routeExpId) {
      setSelectedExperimentId(routeExpId)
    }
  }, [routeExpId, setSelectedExperimentId])

  useEffect(() => {
    if (isOpen && messagesEndRef.current) {
      messagesEndRef.current.scrollIntoView({ behavior: streaming ? 'auto' : 'smooth' })
    }
  }, [messages, isOpen, streaming])

  if (location.pathname === '/assistant') {
    return null
  }

  const effectiveExpId = routeExpId || selectedExperimentId || ''
  const contextOptions = {
    experimentId: useExperimentContext && effectiveExpId ? effectiveExpId : null,
    contextMode: useExperimentContext && effectiveExpId ? 'project' : 'general',
  }

  const handleSend = async (e) => {
    if (e) e.preventDefault()
    if (!input.trim() || streaming) return
    const text = input
    setInput('')
    await sendMessage(text, contextOptions)
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  const handleCopy = async (id, content) => {
    try {
      await navigator.clipboard.writeText(content)
      setCopiedId(id)
      setTimeout(() => setCopiedId(null), 1600)
    } catch {
      // Ignore clipboard errors
    }
  }

  return (
    <>
      <button
        className="floating-ai-fab"
        onClick={() => setIsOpen((prev) => !prev)}
        aria-label={isOpen ? 'Close assistant' : 'Open assistant'}
        type="button"
      >
        {isOpen ? <FiX /> : <FiMessageSquare />}
      </button>

      {isOpen && (
        <div className="floating-chat-window" role="dialog" aria-label="AI Assistant">
          <div className="floating-chat-header">
            <div className="floating-chat-title">
              <span>{activeConversation?.title || 'Assistant'}</span>
            </div>
            <div className="floating-chat-header-actions">
              <button
                type="button"
                className="chatgpt-icon-btn"
                onClick={newConversation}
                title="New chat"
                aria-label="New chat"
              >
                <FiPlus />
              </button>
              <Link
                to="/assistant"
                className="chatgpt-icon-btn"
                title="Open full assistant"
                aria-label="Open full assistant"
                onClick={() => setIsOpen(false)}
              >
                <FiExternalLink />
              </Link>
              <button
                type="button"
                className="chatgpt-icon-btn"
                onClick={() => setIsOpen(false)}
                aria-label="Close"
              >
                <FiX />
              </button>
            </div>
          </div>

          {effectiveExpId && (
            <label className="floating-context-bar">
              <input
                type="checkbox"
                checked={useExperimentContext}
                onChange={(e) => setUseExperimentContext(e.target.checked)}
              />
              <span>Include experiment #{effectiveExpId}</span>
            </label>
          )}

          <div className="floating-chat-messages">
            {messages.length === 0 && (
              <p className="floating-empty">Ask anything or about your experiments.</p>
            )}
            {messages.map((m, idx) => (
              <div key={m.id || idx} className={`message-row ${m.role}`}>
                <div className={`message-bubble ${m.role} ${m.error ? 'is-error' : ''}`}>
                  {m.role === 'assistant' ? (
                    m.content ? (
                      <>
                        <ReactMarkdown
                          components={{
                            code({ inline, className, children, ...props }) {
                              const match = /language-(\w+)/.exec(className || '')
                              return !inline ? (
                                <CodeBlock
                                  code={String(children).replace(/\n$/, '')}
                                  language={match ? match[1] : ''}
                                />
                              ) : (
                                <code className="inline-code" {...props}>
                                  {children}
                                </code>
                              )
                            },
                          }}
                        >
                          {m.content}
                        </ReactMarkdown>
                        {!streaming && (
                          <button
                            type="button"
                            className="chatgpt-action-btn floating-copy-btn"
                            onClick={() => handleCopy(m.id || idx, m.content)}
                          >
                            {copiedId === (m.id || idx) ? <FiCheck /> : <FiCopy />}
                            <span>{copiedId === (m.id || idx) ? 'Copied' : 'Copy'}</span>
                          </button>
                        )}
                      </>
                    ) : (
                      <span className="chatgpt-thinking">Thinking...</span>
                    )
                  ) : (
                    <span>{m.content}</span>
                  )}
                </div>
              </div>
            ))}
            <div ref={messagesEndRef} />
          </div>

          <form onSubmit={handleSend} className="floating-chat-input">
            <textarea
              rows={1}
              placeholder="Ask anything..."
              value={input}
              onChange={(e) => setInput(e.target.value)}
              onKeyDown={handleKeyDown}
              className="floating-textarea"
            />
            {streaming ? (
              <button
                type="button"
                className="chatgpt-send-btn stop"
                onClick={stopStreaming}
                aria-label="Stop"
              >
                <FiSquare />
              </button>
            ) : (
              <button
                type="submit"
                disabled={!input.trim()}
                className="chatgpt-send-btn"
                aria-label="Send"
              >
                <FiSend />
              </button>
            )}
          </form>
        </div>
      )}
    </>
  )
}
