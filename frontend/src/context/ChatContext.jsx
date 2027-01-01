import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react'
import { api } from '../services/api'
import { useAuth } from './AuthContext'

const ChatContext = createContext(null)

function tempId(prefix = 'tmp') {
  return `${prefix}_${Date.now()}_${Math.random().toString(36).slice(2, 8)}`
}

export function ChatProvider({ children }) {
  const { user, isAuthenticated } = useAuth()
  const [conversations, setConversations] = useState([])
  const [activeId, setActiveId] = useState(null)
  const [messages, setMessages] = useState([])
  const [searchQuery, setSearchQuery] = useState('')
  const [loadingList, setLoadingList] = useState(false)
  const [streaming, setStreaming] = useState(false)
  const [providerName, setProviderName] = useState('')
  const [isFallback, setIsFallback] = useState(false)
  const [useExperimentContext, setUseExperimentContext] = useState(false)
  const [selectedExperimentId, setSelectedExperimentId] = useState('')
  const abortRef = useRef(null)

  const loadConversations = useCallback(async (q = '') => {
    if (!isAuthenticated) {
      setConversations([])
      setActiveId(null)
      setMessages([])
      return
    }
    setLoadingList(true)
    try {
      const res = await api.listConversations(q)
      const list = res.data?.conversations || []
      setConversations(list)
      return list
    } catch {
      return []
    } finally {
      setLoadingList(false)
    }
  }, [isAuthenticated])

  const loadConversationMessages = useCallback(async (convId) => {
    if (!convId || !isAuthenticated) {
      setMessages([])
      return
    }
    try {
      const res = await api.getConversation(convId)
      setMessages(res.data?.messages || [])
    } catch {
      setMessages([])
    }
  }, [isAuthenticated])

  // Clear all chat state cleanly when user signs out or switches account
  useEffect(() => {
    if (!isAuthenticated || !user?.id) {
      setConversations([])
      setActiveId(null)
      setMessages([])
      setSearchQuery('')
      setProviderName('')
      setIsFallback(false)
      setSelectedExperimentId('')
      return
    }
    loadConversations('').then((list) => {
      if (list && list.length > 0) {
        setActiveId(list[0].id)
        loadConversationMessages(list[0].id)
      } else {
        setActiveId(null)
        setMessages([])
      }
    })
  }, [isAuthenticated, user?.id, loadConversations, loadConversationMessages])

  const activeConversation = useMemo(
    () => conversations.find((c) => c.id === activeId) || null,
    [conversations, activeId]
  )

  const stopStreaming = useCallback(() => {
    if (abortRef.current) {
      abortRef.current.abort()
      abortRef.current = null
    }
    setStreaming(false)
  }, [])

  const newConversation = useCallback(async () => {
    stopStreaming()
    if (!isAuthenticated) return null
    try {
      const res = await api.createConversation({ title: 'New chat' })
      const conv = res.data?.conversation
      if (conv) {
        setConversations((prev) => [conv, ...prev])
        setActiveId(conv.id)
        setMessages([])
        return conv.id
      }
    } catch {
      // Ignore
    }
    return null
  }, [isAuthenticated, stopStreaming])

  const selectConversation = useCallback(async (id) => {
    if (id === activeId) return
    stopStreaming()
    setActiveId(id)
    await loadConversationMessages(id)
  }, [activeId, stopStreaming, loadConversationMessages])

  const renameConversation = useCallback(async (id, title) => {
    const cleaned = title.trim()
    if (!cleaned) return
    try {
      const res = await api.updateConversation(id, { title: cleaned.slice(0, 120) })
      const updated = res.data?.conversation
      if (updated) {
        setConversations((prev) => prev.map((c) => (c.id === id ? updated : c)))
      }
    } catch {
      // Ignore
    }
  }, [])

  const deleteConversation = useCallback(async (id) => {
    if (id === activeId) stopStreaming()
    try {
      await api.deleteConversation(id)
      setConversations((prev) => {
        const remaining = prev.filter((c) => c.id !== id)
        if (id === activeId) {
          const next = remaining[0]?.id || null
          setActiveId(next)
          if (next) {
            loadConversationMessages(next)
          } else {
            setMessages([])
          }
        }
        return remaining
      })
    } catch {
      // Ignore
    }
  }, [activeId, stopStreaming, loadConversationMessages])

  const searchConversations = useCallback(async (q) => {
    setSearchQuery(q)
    await loadConversations(q)
  }, [loadConversations])

  const runStream = useCallback(async ({ convId, userText, assistantMsgId, experimentId, contextMode, regenerate = false }) => {
    const controller = new AbortController()
    abortRef.current = controller
    setStreaming(true)
    let accumulated = ''
    let resolvedConvId = convId

    try {
      await api.chatStream(
        {
          message: userText,
          conversationId: convId,
          regenerate,
          experimentId: contextMode === 'project' && experimentId ? Number(experimentId) : null,
          contextMode: contextMode === 'project' && experimentId ? 'project' : 'general',
          history: [],
        },
        {
          signal: controller.signal,
          onMeta: (meta) => {
            if (meta.provider) setProviderName(meta.provider)
            setIsFallback(Boolean(meta.is_fallback))
            if (meta.conversation_id && !resolvedConvId) {
              resolvedConvId = meta.conversation_id
              setActiveId(resolvedConvId)
            }
          },
          onDelta: (chunk) => {
            accumulated += chunk
            setMessages((prev) =>
              prev.map((m) => (m.id === assistantMsgId ? { ...m, content: accumulated } : m))
            )
          },
        }
      )
      if (!accumulated.trim()) {
        throw new Error('AI unavailable, try again')
      }
    } catch (err) {
      if (err?.name === 'AbortError') {
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId && !m.content.trim()
              ? { ...m, content: 'Generation stopped.', stopped: true }
              : m
          )
        )
      } else {
        const msg = err?.message || 'AI unavailable, try again'
        setMessages((prev) =>
          prev.map((m) =>
            m.id === assistantMsgId ? { ...m, content: msg, is_error: true, error: true } : m
          )
        )
      }
    } finally {
      if (abortRef.current === controller) abortRef.current = null
      setStreaming(false)
      loadConversations(searchQuery)
      if (resolvedConvId) {
        loadConversationMessages(resolvedConvId)
      }
    }
  }, [loadConversations, loadConversationMessages, searchQuery])

  const sendMessage = useCallback(async (text, { experimentId = null, contextMode = 'general' } = {}) => {
    const trimmed = (text || '').trim()
    if (!trimmed || streaming || !isAuthenticated) return

    let targetConvId = activeId
    if (!targetConvId) {
      targetConvId = await newConversation()
    }
    const userMsg = { id: tempId('u'), role: 'user', content: trimmed }
    const assistantMsgId = tempId('a')
    setMessages((prev) => [...prev, userMsg, { id: assistantMsgId, role: 'assistant', content: '' }])

    await runStream({
      convId: targetConvId,
      userText: trimmed,
      assistantMsgId,
      experimentId,
      contextMode,
      regenerate: false,
    })
  }, [activeId, isAuthenticated, newConversation, runStream, streaming])

  const regenerateLast = useCallback(async ({ experimentId = null, contextMode = 'general' } = {}) => {
    if (streaming || !activeId) return
    const lastUser = [...messages].reverse().find((m) => m.role === 'user')
    if (!lastUser) return

    const assistantMsgId = tempId('a')
    setMessages((prev) => {
      const idx = [...prev].reverse().findIndex((m) => m.role === 'assistant')
      const trimmed = idx === 0 ? prev.slice(0, -1) : prev
      return [...trimmed, { id: assistantMsgId, role: 'assistant', content: '' }]
    })

    await runStream({
      convId: activeId,
      userText: lastUser.content,
      assistantMsgId,
      experimentId,
      contextMode,
      regenerate: true,
    })
  }, [activeId, messages, runStream, streaming])

  const value = useMemo(
    () => ({
      conversations,
      activeConversation: activeConversation || { id: activeId, title: 'New chat', messages },
      messages,
      activeId,
      loadingList,
      searchQuery,
      streaming,
      providerName,
      isFallback,
      useExperimentContext,
      setUseExperimentContext,
      selectedExperimentId,
      setSelectedExperimentId,
      newConversation,
      selectConversation,
      renameConversation,
      deleteConversation,
      searchConversations,
      sendMessage,
      stopStreaming,
      regenerateLast,
    }),
    [
      conversations,
      activeConversation,
      activeId,
      messages,
      loadingList,
      searchQuery,
      streaming,
      providerName,
      isFallback,
      useExperimentContext,
      selectedExperimentId,
      newConversation,
      selectConversation,
      renameConversation,
      deleteConversation,
      searchConversations,
      sendMessage,
      stopStreaming,
      regenerateLast,
    ]
  )

  return <ChatContext.Provider value={value}>{children}</ChatContext.Provider>
}

export function useChat() {
  const ctx = useContext(ChatContext)
  if (!ctx) throw new Error('useChat must be used inside ChatProvider')
  return ctx
}
