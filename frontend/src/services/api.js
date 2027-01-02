import axios from 'axios'

const API_BASE = (import.meta.env.VITE_API_BASE_URL || '').replace(/\/+$/, '')
const SAFE_METHODS = new Set(['get', 'head', 'options'])

let memoryCsrfToken = ''

export const apiUrl = (path) => `${API_BASE}/api${path}`

export function setCsrfToken(token) {
  memoryCsrfToken = token || ''
}

export function getCsrfToken() {
  if (memoryCsrfToken) return memoryCsrfToken
  try {
    const match = document.cookie.match(/(?:^|; )automl_csrf=([^;]*)/)
    return match ? decodeURIComponent(match[1]) : ''
  } catch {
    return ''
  }
}

const API = axios.create({
  baseURL: `${API_BASE}/api`,
  withCredentials: true,
})

API.interceptors.request.use((config) => {
  const method = String(config.method || 'get').toLowerCase()
  if (!SAFE_METHODS.has(method)) {
    const csrf = getCsrfToken()
    if (csrf) {
      config.headers = config.headers || {}
      config.headers['X-CSRF-Token'] = csrf
    }
  }
  return config
})

API.interceptors.response.use(
  (response) => response,
  (error) => {
    const status = error.response?.status
    if (status === 401 && !String(error.config?.url || '').includes('/auth/')) {
      window.dispatchEvent(new CustomEvent('automl:unauthorized'))
    }
    return Promise.reject(error)
  }
)

export const api = {
  // Health
  health: () => API.get('/health'),

  // Auth & accounts
  authStatus: () => API.get('/auth/status'),
  register: (data) => API.post('/auth/register', data),
  login: (data) => API.post('/auth/login', data),
  logout: () => API.post('/auth/logout'),
  me: () => API.get('/auth/me'),
  updateProfile: (data) => API.patch('/auth/profile', data),
  changePassword: (data) => API.post('/auth/change-password', data),
  forgotPassword: (data) => API.post('/auth/forgot-password', data),
  resetPassword: (data) => API.post('/auth/reset-password', data),
  verifyEmail: (data) => API.post('/auth/verify-email', data),
  resendVerification: () => API.post('/auth/resend-verification'),
  deleteAccount: (password) => API.delete('/auth/account', { data: { password } }),
  adminListUsers: () => API.get('/auth/admin/users'),
  adminUpdateUser: (id, data) => API.patch(`/auth/admin/users/${id}`, data),

  // Datasets
  uploadDataset: (file) => {
    const fd = new FormData()
    fd.append('file', file)
    return API.post('/datasets/upload', fd)
  },
  listDatasets: () => API.get('/datasets'),
  listSampleDatasets: () => API.get('/datasets/samples'),
  useSampleDataset: (key) => API.post(`/datasets/samples/${key}/use`),
  getDataset: (id) => API.get(`/datasets/${id}`),
  deleteDataset: (id) => API.delete(`/datasets/${id}`),
  profileDataset: (id) => API.get(`/datasets/${id}/profile`),
  getColumns: (id) => API.get(`/datasets/${id}/columns`),
  getSuitability: (id, targetColumn, problemType) => {
    const params = {}
    if (targetColumn) params.target_column = targetColumn
    if (problemType && problemType !== 'auto') params.problem_type = problemType
    return API.get(`/datasets/${id}/suitability`, { params })
  },

  // Experiments & jobs
  createExperiment: (data) => API.post('/experiments', data),
  listExperiments: () => API.get('/experiments'),
  listMyJobs: () => API.get('/experiments/jobs/mine'),
  getExperiment: (id) => API.get(`/experiments/${id}`),
  deleteExperiment: (id) => API.delete(`/experiments/${id}`),
  analyzeExperiment: (id) => API.post(`/experiments/${id}/analyze`),
  trainExperiment: (id, fastDemo = false) =>
    API.post(`/experiments/${id}/train?fast_demo=${fastDemo}`),
  getExperimentJob: (id) => API.get(`/experiments/${id}/job`),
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
  getProgress: (id) => API.get(`/experiments/${id}/progress`),
  downloadModelUrl: (id) => apiUrl(`/experiments/${id}/download-model`),
  downloadMetaUrl: (id) => apiUrl(`/experiments/${id}/download-metadata`),

  // DB-backed Chat Conversations
  listConversations: (q = '') =>
    API.get('/chat/conversations', { params: q ? { q } : {} }),
  createConversation: (data = {}) => API.post('/chat/conversations', data),
  getConversation: (id) => API.get(`/chat/conversations/${id}`),
  updateConversation: (id, data) => API.patch(`/chat/conversations/${id}`, data),
  deleteConversation: (id) => API.delete(`/chat/conversations/${id}`),

  chat: (message, experimentId = null, contextMode = 'general', history = []) =>
    API.post('/chat', {
      message,
      experiment_id: experimentId,
      context_mode: contextMode,
      history,
    }),

  chatStream: async (
    {
      message,
      conversationId = null,
      regenerate = false,
      experimentId = null,
      contextMode = 'general',
      history = [],
    },
    { onMeta, onDelta, signal } = {}
  ) => {
    const headers = { 'Content-Type': 'application/json' }
    const csrf = getCsrfToken()
    if (csrf) headers['X-CSRF-Token'] = csrf

    const response = await fetch(apiUrl('/chat/stream'), {
      method: 'POST',
      credentials: 'include',
      headers,
      signal,
      body: JSON.stringify({
        message,
        conversation_id: conversationId,
        regenerate,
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
        // Keep default
      }
      if (response.status === 401) {
        window.dispatchEvent(new CustomEvent('automl:unauthorized'))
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
        const line = block.split('\n').find((l) => l.startsWith('data:'))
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
