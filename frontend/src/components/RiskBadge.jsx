import React from 'react';
import { Chip } from '@mui/material';

export default function RiskBadge({ label }) {
  const colorMap = {
    'Low Risk': { color: 'success', text: 'Low Risk' },
    'Medium Risk': { color: 'warning', text: 'Medium Risk' },
    'High Risk': { color: 'error', text: 'High Risk' },
  };
  const meta = colorMap[label] || { color: 'default', text: label };
  return <Chip label={meta.text} color={meta.color} variant="filled" />;
}
