import React, { useEffect, useRef, useState } from 'react'
import { useMatch } from 'react-router-dom'
import {
  FiCheck,
  FiCopy,
  FiEdit2,
  FiMenu,
  FiPlus,
  FiRefreshCw,
  FiSend,
  FiSquare,
  FiTrash2,
  FiX,
} from 'react-icons/fi'
import ReactMarkdown from 'react-markdown'
import { api } from '../services/api'
import { useChat } from '../context/ChatContext'
import CodeBlock from '../components/Common/CodeBlock'

const QUICK_PROMPTS = [
  'Explain overfitting in simple terms',
  'Write a Python function to check palindromes',
  'Compare Random Forest and Gradient Boosting',
  'Summarize how cross-validation prevents leakage',
]

function MarkdownMessage({ content }) {
  return (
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
      {content}
    </ReactMarkdown>
  )
}

export default function Assistant() {
  const {
    conversations,
    activeConversation,
    activeId,
    streaming,
    providerName,
    selectedExperimentId,
    setSelectedExperimentId,
    useExperimentContext,
    setUseExperimentContext,
    newConversation,
    selectConversation,
    renameConversation,
    deleteConversation,
    searchConversations,
    searchQuery,
    messages,
    sendMessage,
    stopStreaming,
    regenerateLast,
  } = useChat()

  const expMatch = useMatch('/experiment/:id')
  const routeExpId = expMatch?.params?.id || ''

  const [experiments, setExperiments] = useState([])
  const [input, setInput] = useState('')
  const [sidebarOpen, setSidebarOpen] = useState(false)
  const [editingId, setEditingId] = useState(null)
  const [editingTitle, setEditingTitle] = useState('')
  const [copiedId, setCopiedId] = useState(null)
  const messagesContainerRef = useRef(null)
  const messagesEndRef = useRef(null)
  const stickToBottomRef = useRef(true)
  const textareaRef = useRef(null)

  useEffect(() => {
    api
      .listExperiments()
      .then((res) => {
        const list = res.data?.experiments || res.data || []
        setExperiments(Array.isArray(list) ? list : [])
      })
      .catch(() => setExperiments([]))
  }, [])

  useEffect(() => {
    if (routeExpId) {
      setSelectedExperimentId(routeExpId)
      setUseExperimentContext(true)
    }
  }, [routeExpId, setSelectedExperimentId, setUseExperimentContext])


  useEffect(() => {
    if (stickToBottomRef.current) {
      messagesEndRef.current?.scrollIntoView({ behavior: streaming ? 'auto' : 'smooth' })
    }
  }, [messages, streaming])

  const handleScroll = () => {
    const el = messagesContainerRef.current
    if (!el) return
    const distance = el.scrollHeight - el.scrollTop - el.clientHeight
    stickToBottomRef.current = distance < 80
  }

  const effectiveExpId = selectedExperimentId || routeExpId || ''
  const contextOptions = {
    experimentId: useExperimentContext && effectiveExpId ? effectiveExpId : null,
    contextMode: useExperimentContext && effectiveExpId ? 'project' : 'general',
  }

  const handleSend = async (textOverride) => {
    const text = typeof textOverride === 'string' ? textOverride : input
    if (!text.trim() || streaming) return
    stickToBottomRef.current = true
    setInput('')
    if (textareaRef.current) textareaRef.current.style.height = 'auto'
    await sendMessage(text, contextOptions)
  }

  const handleKeyDown = (e) => {
    if (e.key === 'Enter' && !e.shiftKey) {
      e.preventDefault()
      handleSend()
    }
  }

  const handleInputChange = (e) => {
    setInput(e.target.value)
    e.target.style.height = 'auto'
    e.target.style.height = `${Math.min(e.target.scrollHeight, 180)}px`
  }

  const startRename = (conv) => {
    setEditingId(conv.id)
    setEditingTitle(conv.title)
  }

  const saveRename = () => {
    if (editingId && editingTitle.trim()) {
      renameConversation(editingId, editingTitle)
    }
    setEditingId(null)
    setEditingTitle('')
  }

  const handleCopy = async (id, content) => {
    try {
      await navigator.clipboard.writeText(content)
      setCopiedId(id)
      setTimeout(() => setCopiedId(null), 1800)
    } catch {
      // Ignore clipboard failures
    }
  }

  const lastAssistantIdx = (() => {
    for (let i = messages.length - 1; i >= 0; i--) {
      if (messages[i].role === 'assistant') return i
    }
    return -1
  })()

  return (
    <div className="chatgpt-shell">
      <aside className={`chatgpt-sidebar ${sidebarOpen ? 'open' : ''}`}>
        <div className="chatgpt-sidebar-top">
          <button
            type="button"
            className="chatgpt-new-btn"
            onClick={() => {
              newConversation()
              setSidebarOpen(false)
            }}
          >
            <FiPlus />
            <span>New chat</span>
          </button>
          <button
            type="button"
            className="chatgpt-icon-btn chatgpt-mobile-close"
            onClick={() => setSidebarOpen(false)}
            aria-label="Close conversation list"
          >
            <FiX />
          </button>
        </div>

        <input
          type="search"
          className="chat-search-input"
          placeholder="Search chats..."
          aria-label="Search conversations"
          value={searchQuery || ''}
          onChange={(e) => searchConversations(e.target.value)}
        />
        <div className="chatgpt-conv-list" role="list">
          {conversations.map((conv) => {
            const isActive = conv.id === activeId
            const isEditing = editingId === conv.id
            return (
              <div
                key={conv.id}
                role="listitem"
                className={`chatgpt-conv-item ${isActive ? 'active' : ''}`}
              >
                {isEditing ? (
                  <input
                    className="chatgpt-rename-input"
                    value={editingTitle}
                    onChange={(e) => setEditingTitle(e.target.value)}
                    onBlur={saveRename}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter') saveRename()
                      if (e.key === 'Escape') {
                        setEditingId(null)
                        setEditingTitle('')
                      }
                    }}
                    autoFocus
                  />
                ) : (
                  <button
                    type="button"
                    className="chatgpt-conv-title"
                    onClick={() => {
                      selectConversation(conv.id)
                      setSidebarOpen(false)
                    }}
                    title={conv.title}
                  >
                    {conv.title}
                  </button>
                )}

                {!isEditing && (
                  <div className="chatgpt-conv-actions">
                    <button
                      type="button"
                      className="chatgpt-icon-btn"
                      onClick={() => startRename(conv)}
                      aria-label={`Rename ${conv.title}`}
                      title="Rename"
                    >
                      <FiEdit2 />
                    </button>
                    <button
                      type="button"
                      className="chatgpt-icon-btn"
                      onClick={() => deleteConversation(conv.id)}
                      aria-label={`Delete ${conv.title}`}
                      title="Delete"
                    >
                      <FiTrash2 />
                    </button>
                  </div>
                )}
              </div>
            )
          })}
        </div>
      </aside>

      {sidebarOpen && (
        <div
          className="chatgpt-sidebar-backdrop"
          onClick={() => setSidebarOpen(false)}
          aria-hidden="true"
        />
      )}

      <section className="chatgpt-main">
        <header className="chatgpt-header">
          <div className="chatgpt-header-left">
            <button
              type="button"
              className="chatgpt-icon-btn chatgpt-mobile-menu"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open conversations"
            >
              <FiMenu />
            </button>
            <div>
              <h1 className="chatgpt-title">{activeConversation?.title || 'Assistant'}</h1>
              {providerName && <span className="chatgpt-provider">{providerName}</span>}
            </div>
          </div>

          <div className="chatgpt-context-controls">
            <label className="chatgpt-context-toggle">
              <input
                type="checkbox"
                checked={useExperimentContext}
                onChange={(e) => setUseExperimentContext(e.target.checked)}
              />
              <span>Experiment context</span>
            </label>
            {useExperimentContext && (
              <select
                className="chatgpt-select"
                value={effectiveExpId}
                onChange={(e) => setSelectedExperimentId(e.target.value)}
                aria-label="Select experiment context"
              >
                <option value="">None (general chat)</option>
                {experiments.map((exp) => (
                  <option key={exp.id} value={String(exp.id)}>
                    #{exp.id} {exp.name || exp.target_column || `Experiment ${exp.id}`}
                  </option>
                ))}
              </select>
            )}
          </div>
        </header>

        <div
          className="chatgpt-messages"
          ref={messagesContainerRef}
          onScroll={handleScroll}
        >
          {messages.length === 0 ? (
            <div className="chatgpt-empty">
              <h2>Ask anything</h2>
              <p>General questions, code, explanations, or context from your experiments.</p>
              <div className="chatgpt-prompt-grid">
                {QUICK_PROMPTS.map((prompt) => (
                  <button
                    key={prompt}
                    type="button"
                    className="chatgpt-prompt-btn"
                    onClick={() => handleSend(prompt)}
                  >
                    {prompt}
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="chatgpt-thread">
              {messages.map((msg, idx) => (
                <article
                  key={msg.id || idx}
                  className={`chatgpt-msg ${msg.role} ${(msg.error || msg.is_error) ? 'is-error' : ''}`}
                >
                  <div className="chatgpt-msg-role">
                    {msg.role === 'user' ? 'You' : 'Assistant'}
                  </div>
                  <div className="chatgpt-msg-body">
                    {msg.role === 'assistant' ? (
                      msg.content ? (
                        <MarkdownMessage content={msg.content} />
                      ) : (
                        <span className="chatgpt-thinking">Thinking...</span>
                      )
                    ) : (
                      <p className="chatgpt-user-text">{msg.content}</p>
                    )}

                    {msg.role === 'assistant' && msg.content && !streaming && (
                      <div className="chatgpt-msg-actions">
                        <button
                          type="button"
                          className="chatgpt-action-btn"
                          onClick={() => handleCopy(msg.id || idx, msg.content)}
                        >
                          {copiedId === (msg.id || idx) ? <FiCheck /> : <FiCopy />}
                          <span>{copiedId === (msg.id || idx) ? 'Copied' : 'Copy'}</span>
                        </button>
                        {idx === lastAssistantIdx && (
                          <button
                            type="button"
                            className="chatgpt-action-btn"
                            onClick={() => regenerateLast(contextOptions)}
                          >
                            <FiRefreshCw />
                            <span>Regenerate</span>
                          </button>
                        )}
                      </div>
                    )}
                  </div>
                </article>
              ))}
              <div ref={messagesEndRef} />
            </div>
          )}
        </div>

        <div className="chatgpt-composer-wrap">
          <div className="chatgpt-composer">
            <textarea
              ref={textareaRef}
              rows={1}
              className="chatgpt-textarea"
              placeholder={
                useExperimentContext && effectiveExpId
                  ? `Message assistant (using experiment #${effectiveExpId})...`
                  : 'Message assistant...'
              }
              value={input}
              onChange={handleInputChange}
              onKeyDown={handleKeyDown}
            />
            {streaming ? (
              <button
                type="button"
                className="chatgpt-send-btn stop"
                onClick={stopStreaming}
                aria-label="Stop generating"
                title="Stop"
              >
                <FiSquare />
              </button>
            ) : (
              <button
                type="button"
                className="chatgpt-send-btn"
                onClick={() => handleSend()}
                disabled={!input.trim()}
                aria-label="Send message"
                title="Send"
              >
                <FiSend />
              </button>
            )}
          </div>
          <p className="chatgpt-hint">Enter to send, Shift+Enter for new line.</p>
        </div>
      </section>
    </div>
  )
}
