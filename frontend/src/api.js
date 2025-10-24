import axios from 'axios';

const API_BASE = process.env.REACT_APP_API_BASE || 'http://localhost:5000';

export const api = axios.create({
  baseURL: API_BASE,
});

export const getOptions = () => api.get('/options').then(r => r.data);
export const postPredict = (payload) => api.post('/predict', payload).then(r => r.data);
export const getStats = () => api.get('/stats').then(r => r.data);
