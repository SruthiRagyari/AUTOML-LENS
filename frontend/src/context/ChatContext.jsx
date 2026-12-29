import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../services/api'

const STORAGE_KEY = 'automl_lens_conversations_v1'
const ACTIVE_KEY = 'automl_lens_active_conversation_v1'
const MAX_HISTORY_MESSAGES = 30

const ChatContext = createContext(null)

function makeId(prefix = 'id') {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`
}

function createEmptyConversation(title = 'New chat') {
  const now = new Date().toISOString()
  return {
    id: makeId('conv'),
    title,
    createdAt: now,
    updatedAt: now,
    messages: [],
  }
}

function loadInitialConversations() {
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY)
    if (raw) {
      const parsed = JSON.parse(raw)
      if (Array.isArray(parsed) && parsed.length > 0) {
        return parsed
      }
    }
  } catch {
    // Ignore storage read errors
  }
  return [createEmptyConversation()]
}

function loadInitialActiveId(conversations) {
  try {
    const saved = window.localStorage.getItem(ACTIVE_KEY)
    if (saved && conversations.some((c) => c.id === saved)) {
      return saved
    }
  } catch {
    // Ignore storage read errors
  }
  return conversations[0]?.id || ''
}

function buildTitle(text) {
  const cleaned = text.replace(/\s+/g, ' ').trim()
  if (!cleaned) return 'New chat'
  return cleaned.length > 40 ? `${cleaned.slice(0, 40)}...` : cleaned
}

export function ChatProvider({ children }) {
  const [conversations, setConversations] = useState(loadInitialConversations)
  const [activeId, setActiveId] = useState(() => loadInitialActiveId(loadInitialConversations()))
  const [streaming, setStreaming] = useState(false)
  const [providerName, setProviderName] = useState('')
  const [useExperimentContext, setUseExperimentContext] = useState(true)
  const [selectedExperimentId, setSelectedExperimentId] = useState('')
  const abortRef = useRef(null)

  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(conversations))
    } catch {
      // Ignore storage quota errors
    }
  }, [conversations])

  useEffect(() => {
    try {
      if (activeId) {
        window.localStorage.setItem(ACTIVE_KEY, activeId)
      }
    } catch {
      // Ignore storage errors
    }
  }, [activeId])

  useEffect(() => {
    if (!conversations.some((c) => c.id === activeId)) {
      if (conversations.length > 0) {
        setActiveId(conversations[0].id)
      } else {
        const fresh = createEmptyConversation()
        setConversations([fresh])
        setActiveId(fresh.id)
      }
    }
  }, [conversations, activeId])

  const activeConversation = useMemo(
    () => conversations.find((c) => c.id === activeId) || conversations[0],
    [conversations, activeId]
  )

  const stopStreaming = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
    setStreaming(false)
  }, [])

  const newConversation = useCallback(() => {
    stopStreaming()
    const fresh = createEmptyConversation()
    setConversations((prev) => [fresh, ...prev])
    setActiveId(fresh.id)
    return fresh.id
  }, [stopStreaming])

  const selectConversation = useCallback(
    (id) => {
      if (id === activeId) return
      stopStreaming()
      setActiveId(id)
    },
    [activeId, stopStreaming]
  )

  const renameConversation = useCallback((id, title) => {
    const cleaned = title.trim()
    if (!cleaned) return
    setConversations((prev) =>
      prev.map((c) =>
        c.id === id ? { ...c, title: cleaned.slice(0, 80), updatedAt: new Date().toISOString() } : c
      )
    )
  }, [])

  const deleteConversation = useCallback(
    (id) => {
      if (id === activeId) stopStreaming()
      setConversations((prev) => {
        const remaining = prev.filter((c) => c.id !== id)
        if (remaining.length === 0) {
          const fresh = createEmptyConversation()
          setActiveId(fresh.id)
          return [fresh]
        }
        if (id === activeId) {
          setActiveId(remaining[0].id)
        }
        return remaining
      })
    },
    [activeId, stopStreaming]
  )

  const runStream = useCallback(
    async ({ convId, userText, priorMessages, assistantMsgId, experimentId, contextMode }) => {
      const controller = new AbortController()
      abortRef.current = controller
      setStreaming(true)

      // Send ONLY prior messages in history; never duplicate the current message.
      const history = priorMessages
        .filter((m) => (m.role === 'user' || m.role === 'assistant') && !m.error && m.content?.trim())
        .slice(-MAX_HISTORY_MESSAGES)
        .map((m) => ({ role: m.role, content: m.content }))

      let accumulated = ''

      try {
        await api.chatStream(
          {
            message: userText,
            experimentId: contextMode === 'project' && experimentId ? Number(experimentId) : null,
            contextMode: contextMode === 'project' && experimentId ? 'project' : 'general',
            history,
          },
          {
            signal: controller.signal,
            onMeta: (meta) => {
              if (meta.provider) setProviderName(meta.provider)
              setConversations((prev) =>
                prev.map((c) => {
                  if (c.id !== convId) return c
                  return {
                    ...c,
                    messages: c.messages.map((m) =>
                      m.id === assistantMsgId
                        ? { ...m, provider: meta.provider, isFallback: Boolean(meta.is_fallback) }
                        : m
                    ),
                  }
                })
              )
            },
            onDelta: (chunk) => {
              accumulated += chunk
              setConversations((prev) =>
                prev.map((c) => {
                  if (c.id !== convId) return c
                  return {
                    ...c,
                    updatedAt: new Date().toISOString(),
                    messages: c.messages.map((m) =>
                      m.id === assistantMsgId ? { ...m, content: accumulated } : m
                    ),
                  }
                })
              )
            },
          }
        )

        if (!accumulated.trim()) {
          throw new Error('AI unavailable, try again')
        }
      } catch (err) {
        if (err?.name === 'AbortError') {
          // User pressed Stop; keep whatever text has already streamed.
          setConversations((prev) =>
            prev.map((c) => {
              if (c.id !== convId) return c
              const msgs = c.messages.map((m) =>
                m.id === assistantMsgId && !m.content.trim()
                  ? { ...m, content: 'Generation stopped.', stopped: true }
                  : m
              )
              return { ...c, messages: msgs, updatedAt: new Date().toISOString() }
            })
          )
        } else {
          const message =
            err?.message && (err.message.includes('limit') || err.message.includes('Too many'))
              ? err.message
              : 'AI unavailable, try again'
          setConversations((prev) =>
            prev.map((c) => {
              if (c.id !== convId) return c
              return {
                ...c,
                updatedAt: new Date().toISOString(),
                messages: c.messages.map((m) =>
                  m.id === assistantMsgId
                    ? { ...m, content: message, error: true }
                    : m
                ),
              }
            })
          )
        }
      } finally {
        if (abortRef.current === controller) {
          abortRef.current = null
        }
        setStreaming(false)
      }
    },
    []
  )

  const sendMessage = useCallback(
    async (text, { experimentId = null, contextMode = 'general' } = {}) => {
      const trimmed = (text || '').trim()
      if (!trimmed || streaming || !activeConversation) return

      const convId = activeConversation.id
      const priorMessages = activeConversation.messages
      const now = new Date().toISOString()
      const userMsg = { id: makeId('msg'), role: 'user', content: trimmed, createdAt: now }
      const assistantMsgId = makeId('msg')
      const assistantPlaceholder = {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        createdAt: now,
      }

      const isFirstUserMessage = !priorMessages.some((m) => m.role === 'user')
      setConversations((prev) =>
        prev.map((c) => {
          if (c.id !== convId) return c
          return {
            ...c,
            title: isFirstUserMessage && c.title === 'New chat' ? buildTitle(trimmed) : c.title,
            updatedAt: now,
            messages: [...c.messages, userMsg, assistantPlaceholder],
          }
        })
      )

      await runStream({
        convId,
        userText: trimmed,
        priorMessages,
        assistantMsgId,
        experimentId,
        contextMode,
      })
    },
    [activeConversation, runStream, streaming]
  )

  const regenerateLast = useCallback(
    async ({ experimentId = null, contextMode = 'general' } = {}) => {
      if (streaming || !activeConversation) return
      const msgs = activeConversation.messages
      let lastUserIdx = -1
      for (let i = msgs.length - 1; i >= 0; i--) {
        if (msgs[i].role === 'user') {
          lastUserIdx = i
          break
        }
      }
      if (lastUserIdx < 0) return

      const lastUser = msgs[lastUserIdx]
      const priorMessages = msgs.slice(0, lastUserIdx)
      const assistantMsgId = makeId('msg')
      const assistantPlaceholder = {
        id: assistantMsgId,
        role: 'assistant',
        content: '',
        createdAt: new Date().toISOString(),
      }

      const convId = activeConversation.id
      setConversations((prev) =>
        prev.map((c) => {
          if (c.id !== convId) return c
          return {
            ...c,
            updatedAt: new Date().toISOString(),
            messages: [...msgs.slice(0, lastUserIdx + 1), assistantPlaceholder],
          }
        })
      )

      await runStream({
        convId,
        userText: lastUser.content,
        priorMessages,
        assistantMsgId,
        experimentId,
        contextMode,
      })
    },
    [activeConversation, runStream, streaming]
  )

  const value = useMemo(
    () => ({
      conversations,
      activeConversation,
      activeId,
      streaming,
      providerName,
      useExperimentContext,
      setUseExperimentContext,
      selectedExperimentId,
      setSelectedExperimentId,
      newConversation,
      selectConversation,
      renameConversation,
      deleteConversation,
      sendMessage,
      stopStreaming,
      regenerateLast,
    }),
    [
      conversations,
      activeConversation,
      activeId,
      streaming,
      providerName,
      useExperimentContext,
      selectedExperimentId,
      newConversation,
      selectConversation,
      renameConversation,
      deleteConversation,
      sendMessage,
      stopStreaming,
      regenerateLast,
    ]
  )

  return <ChatContext.Provider value={value}>{children}</ChatContext.Provider>
}

export function useChat() {
  const ctx = useContext(ChatContext)
  if (!ctx) {
    throw new Error('useChat must be used inside ChatProvider')
  }
  return ctx
}
