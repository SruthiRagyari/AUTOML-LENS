import axios from 'axios'

// Production API origin.
//
// Set VITE_API_BASE_URL (e.g. https://api.automl-lens.example) when the frontend is
// hosted on a different origin than the FastAPI backend. When it is empty the app
// calls its own origin ('/api'), which is the default used in development and when the
// backend serves the built frontend from the same domain.
//
// Only the public backend URL belongs here - never an API key or admin token.
const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '')
const ADMIN_TOKEN_KEY = 'automl_lens_admin_token'

/** Absolute (or root-relative) URL for an API path, honouring VITE_API_BASE_URL. */
export const apiUrl = (path) => `${API_BASE}/api${path}`

export function getAdminToken() {
  try {
    return window.sessionStorage.getItem(ADMIN_TOKEN_KEY) || ''
  } catch {
    return ''
  }
}

export function setAdminToken(token) {
  try {
    if (token && token.trim()) {
      window.sessionStorage.setItem(ADMIN_TOKEN_KEY, token.trim())
    } else {
      window.sessionStorage.removeItem(ADMIN_TOKEN_KEY)
    }
  } catch {
    // Ignore storage access errors
  }
}

export function clearAdminToken() {
  setAdminToken('')
}

/**
 * Ask the user for an admin token via the global modal.
 * Resolves with the entered token string, or null if cancelled.
 */
export function requestAdminToken(reason = 'Admin token required for this action.') {
  return new Promise((resolve) => {
    window.dispatchEvent(
      new CustomEvent('automl:admin-token-required', {
        detail: { reason, resolve },
      })
    )
  })
}

const API = axios.create({ baseURL: `${API_BASE}/api` })

API.interceptors.request.use((config) => {
  const token = getAdminToken()
  if (token) {
    config.headers = config.headers || {}
    config.headers['X-Admin-Token'] = token
  }
  return config
})

// Prompt once for the session admin token when a protected action returns 401.
API.interceptors.response.use(
  (response) => response,
  async (error) => {
    const status = error.response?.status
    const detail = String(error.response?.data?.detail || '')
    const config = error.config

    if (
      status === 401 &&
      config &&
      !config._adminRetry &&
      detail.toLowerCase().includes('admin token')
    ) {
      const reason = detail.toLowerCase().includes('invalid')
        ? 'That admin token was rejected. Please enter a valid token.'
        : 'Enter the admin token for this browser session to continue.'
      const token = await requestAdminToken(reason)
      if (token) {
        config._adminRetry = true
        config.headers = config.headers || {}
        config.headers['X-Admin-Token'] = token
        return API.request(config)
      }
    }

    console.error('API Error:', error.response?.data || error.message)
    return Promise.reject(error)
  }
)

export const api = {
  // Health
  health: () => API.get('/health'),

  // Datasets
  uploadDataset: (file) => {
    const fd = new FormData()
    fd.append('file', file)
    return API.post('/datasets/upload', fd)
  },
  listDatasets: () => API.get('/datasets'),
  getDataset: (id) => API.get(`/datasets/${id}`),
  deleteDataset: (id) => API.delete(`/datasets/${id}`),
  profileDataset: (id) => API.get(`/datasets/${id}/profile`),
  getColumns: (id) => API.get(`/datasets/${id}/columns`),

  // Experiments
  createExperiment: (data) => API.post('/experiments', data),
  listExperiments: () => API.get('/experiments'),
  getExperiment: (id) => API.get(`/experiments/${id}`),
  deleteExperiment: (id) => API.delete(`/experiments/${id}`),
  analyzeExperiment: (id) => API.post(`/experiments/${id}/analyze`),
  trainExperiment: (id, fastDemo = false) => API.post(`/experiments/${id}/train?fast_demo=${fastDemo}`),
  getExperimentStatus: (id) => API.get(`/experiments/${id}/status`),
  getResults: (id) => API.get(`/experiments/${id}/results`),
  getModels: (id) => API.get(`/experiments/${id}/models`),
  getModelsCatalog: () => API.get('/experiments/models/catalog'),
  getExplainability: (id) => API.get(`/experiments/${id}/explainability`),
  predict: (id, features) => API.post(`/experiments/${id}/predict`, features),
  batchPredict: (id, file) => {
    const fd = new FormData()
    fd.append('file', file)
    return API.post(`/experiments/${id}/batch-predict`, fd)
  },
  getReport: (id) => API.get(`/experiments/${id}/report`),
  getInputSchema: (id) => API.get(`/experiments/${id}/input-schema`),
  getBenchmarksSummary: () => API.get('/experiments/benchmarks/summary'),
  downloadBenchmarkReportUrl: () => apiUrl('/experiments/benchmarks/report'),
  // Suitability: blocking issues vs warnings, target distribution, task type.
  getSuitability: (id, targetColumn, problemType) => {
    const params = {}
    if (targetColumn) params.target_column = targetColumn
    if (problemType && problemType !== 'auto') params.problem_type = problemType
    return API.get(`/datasets/${id}/suitability`, { params })
  },
  // Real observed training state (live, or the persisted final snapshot).
  getProgress: (id) => API.get(`/experiments/${id}/progress`),
  downloadModelUrl: (id) => apiUrl(`/experiments/${id}/download-model`),
  downloadMetaUrl: (id) => apiUrl(`/experiments/${id}/download-metadata`),

  // Chat
  chat: (message, experimentId = null, contextMode = 'general', history = []) =>
    API.post('/chat', {
      message,
      experiment_id: experimentId,
      context_mode: contextMode,
      history,
    }),

  /**
   * Stream chat replies via SSE from POST /api/chat/stream.
   * Calls onMeta(meta), onDelta(textChunk), and resolves when done.
   */
  chatStream: async (
    { message, experimentId = null, contextMode = 'general', history = [] },
    { onMeta, onDelta, signal } = {}
  ) => {
    const headers = { 'Content-Type': 'application/json' }
    const token = getAdminToken()
    if (token) headers['X-Admin-Token'] = token

    const response = await fetch(apiUrl('/chat/stream'), {
      method: 'POST',
      headers,
      signal,
      body: JSON.stringify({
        message,
        experiment_id: experimentId,
        context_mode: contextMode,
        history,
      }),
    })

    if (!response.ok) {
      let detail = 'AI unavailable, try again'
      try {
        const errJson = await response.json()
        if (errJson?.detail) detail = String(errJson.detail)
      } catch {
        // Keep default message
      }
      throw new Error(detail)
    }

    if (!response.body) {
      throw new Error('AI unavailable, try again')
    }

    const reader = response.body.getReader()
    const decoder = new TextDecoder()
    let buffer = ''

    while (true) {
      const { value, done } = await reader.read()
      if (done) break
      buffer += decoder.decode(value, { stream: true })

      const parts = buffer.split('\n\n')
      buffer = parts.pop() || ''

      for (const block of parts) {
        const line = block
          .split('\n')
          .find((l) => l.startsWith('data:'))
        if (!line) continue
        const raw = line.slice(5).trim()
        if (!raw) continue
        let event
        try {
          event = JSON.parse(raw)
        } catch {
          continue
        }
        if (event.type === 'meta' && onMeta) {
          onMeta(event)
        } else if (event.type === 'delta' && event.text && onDelta) {
          onDelta(event.text)
        } else if (event.type === 'error') {
          throw new Error(event.error || 'AI unavailable, try again')
        }
      }
    }
  },
}

export default API
