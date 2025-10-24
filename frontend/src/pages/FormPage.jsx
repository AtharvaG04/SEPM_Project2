import React, { useEffect, useMemo, useState } from 'react';
import { Box, Container, Typography, Grid, TextField, MenuItem, Slider, Button, Card, CardContent, Divider, Stack } from '@mui/material';
import RiskBadge from '../components/RiskBadge';
import { getOptions, postPredict } from '../api';

export default function FormPage() {
  const [opts, setOpts] = useState({ cities: [], favourite_dishes: [], employment_statuses: [], marital_statuses: [], genders: [] });
  const [form, setForm] = useState({
    age: '',
    gender: 'Male',
    height_cm: '',
    weight_kg: '',
    city: '',
    favourite_dish: '',
    fast_food_freq: 0,
    employment_status: '',
    marital_status: '',
  });
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);

  useEffect(() => {
    getOptions().then(setOpts).catch(() => {});
  }, []);

  const BMI = useMemo(() => {
    const h = parseFloat(form.height_cm);
    const w = parseFloat(form.weight_kg);
    if (!h || !w) return '';
    const m = h / 100.0;
    if (m <= 0) return '';
    return (w / (m*m)).toFixed(2);
  }, [form.height_cm, form.weight_kg]);

  const handleChange = (field) => (e, v) => {
    const value = typeof v === 'number' ? v : e.target.value;
    setForm((f) => ({ ...f, [field]: value }));
  };

  const handleSubmit = async () => {
    setLoading(true);
    setResult(null);
    try {
      const payload = {
        age: Number(form.age),
        gender: form.gender,
        city: form.city,
        favourite_dish: form.favourite_dish,
        employment_status: form.employment_status,
        marital_status: form.marital_status,
        height_cm: Number(form.height_cm),
        weight_kg: Number(form.weight_kg),
      };
      const res = await postPredict(payload);
      setResult(res);
    } catch (e) {
      setResult({ error: 'Prediction failed' });
    } finally {
      setLoading(false);
    }
  };

  return (
    <Container maxWidth="md" sx={{ py: 4 }}>
      <Typography variant="h4" gutterBottom>Insurance Health Risk Predictor</Typography>
      <Card>
        <CardContent>
          <Grid container spacing={2}>
            <Grid item xs={12} sm={6}>
              <TextField label="Age" fullWidth type="number" value={form.age} onChange={handleChange('age')} />
            </Grid>
            <Grid item xs={12} sm={6}>
              <TextField select label="Gender" fullWidth value={form.gender} onChange={handleChange('gender')}>
                {opts.genders.map(g => <MenuItem key={g} value={g}>{g}</MenuItem>)}
              </TextField>
            </Grid>

            <Grid item xs={12} sm={6}>
              <TextField label="Height (cm)" fullWidth type="number" value={form.height_cm} onChange={handleChange('height_cm')} />
            </Grid>
            <Grid item xs={12} sm={6}>
              <TextField label="Weight (kg)" fullWidth type="number" value={form.weight_kg} onChange={handleChange('weight_kg')} />
            </Grid>
            <Grid item xs={12}>
              <TextField label="BMI (auto)" fullWidth value={BMI} InputProps={{ readOnly: true }} />
            </Grid>

            <Grid item xs={12} sm={6}>
              <TextField select label="Area/City" fullWidth value={form.city} onChange={handleChange('city')}>
                {opts.cities.map(c => <MenuItem key={c} value={c}>{c}</MenuItem>)}
              </TextField>
            </Grid>
            <Grid item xs={12} sm={6}>
              <TextField select label="Favorite Fast Food Dish" fullWidth value={form.favourite_dish} onChange={handleChange('favourite_dish')}>
                {opts.favourite_dishes.map(d => <MenuItem key={d} value={d}>{d}</MenuItem>)}
              </TextField>
            </Grid>

            <Grid item xs={12}>
              <Typography gutterBottom>Fast Food Frequency Per Week</Typography>
              <Slider min={0} max={14} value={form.fast_food_freq} onChange={handleChange('fast_food_freq')} valueLabelDisplay="auto" />
            </Grid>

            <Grid item xs={12} sm={6}>
              <TextField select label="Employment Status" fullWidth value={form.employment_status} onChange={handleChange('employment_status')}>
                {opts.employment_statuses.map(v => <MenuItem key={v} value={v}>{v}</MenuItem>)}
              </TextField>
            </Grid>
            <Grid item xs={12} sm={6}>
              <TextField select label="Marital Status" fullWidth value={form.marital_status} onChange={handleChange('marital_status')}>
                {opts.marital_statuses.map(v => <MenuItem key={v} value={v}>{v}</MenuItem>)}
              </TextField>
            </Grid>

            <Grid item xs={12}>
              <Stack direction="row" spacing={2} alignItems="center">
                <Button variant="contained" onClick={handleSubmit} disabled={loading}>Submit</Button>
                {result && !result.error && (
                  <>
                    <RiskBadge label={result.risk_category} />
                    <Typography>Confidence: {(result.confidence * 100).toFixed(1)}%</Typography>
                    <Divider orientation="vertical" flexItem />
                    <Typography>Suggested Monthly Premium: ₹{result.premium}</Typography>
                  </>
                )}
                {result?.error && <Typography color="error">{result.error}</Typography>}
              </Stack>
            </Grid>
          </Grid>
        </CardContent>
      </Card>
    </Container>
  );
}
