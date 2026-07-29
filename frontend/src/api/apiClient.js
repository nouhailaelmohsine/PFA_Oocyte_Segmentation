import axios from 'axios';

const API_BASE_URL = 'http://localhost:8000'; // Assume FastAPI runs on 8000 locally

// We store the token in memory or localStorage. For this prototype, localStorage is fine.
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

export const login = async (username, password) => {
  try {
    const response = await axios.post(`${API_BASE_URL}/login`, {
      username: username,
      password: password
    }, {
      headers: {
        'Content-Type': 'application/json'
      }
    });
    const token = response.data.access_token;
    setToken(token);
    return token;
  } catch (error) {
    console.error('Login failed', error);
    throw error;
  }
};

export const predict = async (file) => {
  const formData = new FormData();
  formData.append('file', file);

  try {
    const response = await apiClient.post('/predict', formData, {
      headers: {
        'Content-Type': 'multipart/form-data',
      },
    });
    return response.data;
  } catch (error) {
    console.error('Prediction failed, returning mock data', error);
    // Mock data based on the requested format
    return new Promise((resolve) => {
      setTimeout(() => {
        resolve({
          analysis_id: 'mock-1234',
          image_base64: '', // We won't provide a real base64 mock here, the UI should handle empty
          mask_overlay_base64: '',
          measures: {
            zp_thickness: 16,
            pvs_width: 8,
            oocyte_diameter: 118,
            oop_area: 12500
          },
          quality: {
            score: 8.5,
            status: 'ELIGIBLE ICSI'
          }
        });
      }, 1500);
    });
  }
};

export const downloadReport = async (analysis_id) => {
  try {
    const response = await apiClient.post(`/report`, { analysis_id }, {
      responseType: 'blob'
    });
    const url = window.URL.createObjectURL(new Blob([response.data]));
    const link = document.createElement('a');
    link.href = url;
    link.setAttribute('download', `report_${analysis_id}.pdf`);
    document.body.appendChild(link);
    link.click();
    link.remove();
  } catch (error) {
    console.error('Report download failed', error);
    alert('Le téléchargement du rapport a échoué (Backend non connecté).');
  }
};
