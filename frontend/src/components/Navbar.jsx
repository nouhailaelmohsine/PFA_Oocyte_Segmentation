import React from 'react';
import { Link, useNavigate } from 'react-router-dom';
import { Activity, LogOut, LogIn } from 'lucide-react';
import { logout } from '../api/apiClient';

const Navbar = () => {
  const navigate = useNavigate();
  const token = localStorage.getItem('access_token');

  const handleLogout = () => {
    logout();
    navigate('/login');
  };

  return (
    <nav style={{ padding: '1.5rem 0', borderBottom: '1px solid var(--color-border)', backgroundColor: 'var(--color-bg-light)' }}>
      <div className="container flex items-center justify-between">
        <div className="flex items-center gap-2">
          <div style={{ backgroundColor: 'var(--color-primary)', padding: '0.5rem', borderRadius: '8px', color: 'white' }}>
            <Activity size={24} />
          </div>
          <Link to="/" style={{ textDecoration: 'none', color: 'var(--color-text-main)', fontSize: '1.25rem', fontWeight: 600, letterSpacing: '1px', fontFamily: 'var(--font-mono)' }}>
            OOCYTE.LAB
          </Link>
        </div>
        
        <div className="flex items-center gap-6">
          <Link to="/" style={{ textDecoration: 'none', color: 'var(--color-text-main)', fontWeight: 500, fontSize: '0.9rem' }}>Accueil</Link>
          <Link to="/console" style={{ textDecoration: 'none', color: 'var(--color-text-main)', fontWeight: 500, fontSize: '0.9rem' }}>Console</Link>
          
          {token ? (
            <button onClick={handleLogout} className="btn btn-outline" style={{ padding: '0.5rem 1rem', fontSize: '0.875rem', borderColor: '#ff4d4f', color: '#ff4d4f' }}>
              <LogOut size={16} /> Déconnexion
            </button>
          ) : (
            <Link to="/login" className="btn btn-primary" style={{ padding: '0.5rem 1rem', fontSize: '0.875rem' }}>
              <LogIn size={16} /> Se connecter
            </Link>
          )}
        </div>
      </div>
    </nav>
  );
};

export default Navbar;
