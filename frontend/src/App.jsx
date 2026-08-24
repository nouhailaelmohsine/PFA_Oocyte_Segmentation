import React from 'react';
import { BrowserRouter as Router, Routes, Route } from 'react-router-dom';
import Navbar from './components/Navbar';
import Home from './components/Home';
import Console from './components/Console';
import Login from './components/Login';
import './index.css';

function App() {
  return (
    <Router>
      <div style={{ display: 'flex', flexDirection: 'column', minHeight: '100vh' }}>
        <Navbar />
        <main style={{ flex: 1 }}>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/login" element={<Login />} />
            <Route path="/register" element={<Login />} />
            <Route path="/console" element={<Console />} />
          </Routes>
        </main>
        
        <footer style={{ borderTop: '1px solid var(--color-border)', padding: '2rem 0', textAlign: 'center', backgroundColor: 'var(--color-bg-light)', color: 'var(--color-text-light)', fontSize: '0.875rem', fontFamily: 'var(--font-mono)' }}>
          © Oocyte.Lab — Pipeline UNet++ · Morphométrie · Rapport ICSI
        </footer>
      </div>
    </Router>
  );
}

export default App;