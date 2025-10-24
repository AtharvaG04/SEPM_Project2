import React, { useEffect, useState } from 'react';
import { Container, Typography, Card, CardContent, Grid } from '@mui/material';
import { Bar, Doughnut } from 'react-chartjs-2';
import { Chart, ArcElement, BarElement, CategoryScale, LinearScale, Legend, Tooltip } from 'chart.js';
import { getStats } from '../api';

Chart.register(ArcElement, BarElement, CategoryScale, LinearScale, Legend, Tooltip);

export default function Dashboard() {
  const [data, setData] = useState(null);

  useEffect(() => {
    getStats().then(setData).catch(() => {});
  }, []);

  if (!data) return (
    <Container maxWidth="lg" sx={{ py: 4 }}>
      <Typography variant="h5">Loading...</Typography>
    </Container>
  );

  const risk = data.risk_distribution || {};
  const city = data.city_wise || { cities: [], low: [], medium: [], high: [] };

  return (
    <Container maxWidth="lg" sx={{ py: 4 }}>
      <Typography variant="h4" gutterBottom>Dashboard</Typography>
      <Grid container spacing={3}>
        <Grid item xs={12} md={4}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>Risk Distribution</Typography>
              <Doughnut data={{
                labels: ['Low Risk', 'Medium Risk', 'High Risk'],
                datasets: [{
                  label: 'Count',
                  data: [risk['Low Risk'] || 0, risk['Medium Risk'] || 0, risk['High Risk'] || 0],
                  backgroundColor: ['#7fc97f', '#fdc086', '#ef3b2c']
                }]
              }} />
            </CardContent>
          </Card>
        </Grid>
        <Grid item xs={12} md={8}>
          <Card>
            <CardContent>
              <Typography variant="h6" gutterBottom>City-wise Segments (Top 10)</Typography>
              <Bar data={{
                labels: city.cities,
                datasets: [
                  { label: 'Low', backgroundColor: '#7fc97f', data: city.low },
                  { label: 'Medium', backgroundColor: '#fdc086', data: city.medium },
                  { label: 'High', backgroundColor: '#ef3b2c', data: city.high },
                ]
              }} options={{
                responsive: true,
                plugins: { legend: { position: 'top' } },
                scales: { x: { stacked: true }, y: { stacked: true } }
              }} />
            </CardContent>
          </Card>
        </Grid>
      </Grid>
    </Container>
  );
}
