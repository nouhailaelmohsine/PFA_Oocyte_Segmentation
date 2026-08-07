import axios from 'axios';

const API_BASE_URL = import.meta.env.VITE_API_BASE_URL || 'http://localhost:8000';

const getToken = () => localStorage.getItem('access_token');
const setToken = (token) => localStorage.setItem('access_token', token);

const apiClient = axios.create({
  baseURL: API_BASE_URL,
});

apiClient.interceptors.request.use((config) => {
  const token = getToken();
  if (token) {
    config.headers.Authorization = `Bearer ${token}`;
  }
  return config;
});

// ── Auth ────────────────────────────────────────────────────

export const login = async (username, password) => {
  const response = await axios.post(`${API_BASE_URL}/login`, {
    username,
    password,
  });
  const token = response.data.access_token;
  setToken(token);
  return token;
};

export const register = async (username, email, password, role = 'biologiste') => {
  const response = await axios.post(`${API_BASE_URL}/register`, {
    username,
    email,
    password,
    role,
  });
  return response.data; // { username, email, role }
};

export const logout = () => {
  localStorage.removeItem('access_token');
};

// ── Analyse ─────────────────────────────────────────────────

export const predict = async (file, pixelSizeUm) => {
  const formData = new FormData();

  formData.append('file', file);
  formData.append('pixel_size_um', pixelSizeUm);

  const response = await apiClient.post('/predict', formData, {
    headers: {
      'Content-Type': 'multipart/form-data',
    },
  });

  return response.data;
};

// ── Rapport ─────────────────────────────────────────────────

export const downloadReport = async (analysis_id, patient_id = null, clinician_name = null) => {
  const response = await apiClient.post(
    '/report',
    { analysis_id, patient_id, clinician_name },
    { responseType: 'blob' }
  );
  const url = window.URL.createObjectURL(new Blob([response.data]));
  const link = document.createElement('a');
  link.href = url;
  link.setAttribute('download', `rapport_${analysis_id}.pdf`);
  document.body.appendChild(link);
  link.click();
  link.remove();
  window.URL.revokeObjectURL(url);
};
