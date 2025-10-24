import React from 'react';
import { Routes, Route, Link, useLocation } from 'react-router-dom';
import { AppBar, Box, Button, Container, Toolbar, Typography } from '@mui/material';
import FormPage from './pages/FormPage';
import Dashboard from './pages/Dashboard';

function Nav() {
  const loc = useLocation();
  return (
    <AppBar position="static">
      <Toolbar>
        <Typography variant="h6" sx={{ flexGrow: 1 }}>Insurance Risk</Typography>
        <Button color="inherit" component={Link} to="/" disabled={loc.pathname === '/'}>Form</Button>
        <Button color="inherit" component={Link} to="/dashboard" disabled={loc.pathname === '/dashboard'}>Dashboard</Button>
      </Toolbar>
    </AppBar>
  );
}

export default function App() {
  return (
    <Box>
      <Nav />
      <Container maxWidth="lg" sx={{ py: 2 }}>
        <Routes>
          <Route path="/" element={<FormPage />} />
          <Route path="/dashboard" element={<Dashboard />} />
        </Routes>
      </Container>
    </Box>
  );
}
