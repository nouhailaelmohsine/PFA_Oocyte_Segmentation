import React, { useState } from 'react';
import { useNavigate, useLocation } from 'react-router-dom';
import { login, register } from '../api/apiClient';
import { Lock, User, Mail, ArrowRight, Eye, EyeOff } from 'lucide-react';

const ROLES = [
  { value: 'biologiste', label: 'Biologiste' },
  { value: 'medecin',    label: 'Médecin / Clinicien' },
];

const Login = () => {
  const location = useLocation();
  const navigate = useNavigate();

  // Le mode initial est déterminé par l'URL : /register → inscription, sinon connexion.
  const [mode, setMode]           = useState(location.pathname === '/register' ? 'register' : 'login');
  const [username, setUsername]   = useState('');
  const [email, setEmail]         = useState('');
  const [password, setPassword]   = useState('');
  const [role, setRole]           = useState('biologiste');
  const [showPwd, setShowPwd]     = useState(false);
  const [error, setError]         = useState('');
  const [success, setSuccess]     = useState('');
  const [loading, setLoading]     = useState(false);

  const resetForm = () => { setUsername(''); setEmail(''); setPassword(''); setError(''); setSuccess(''); };

  const handleSubmit = async (e) => {
    e.preventDefault();
    setError(''); setSuccess('');
    setLoading(true);

    try {
      if (mode === 'login') {
        await login(username, password);
        navigate('/console');
      } else {
        await register(username, email, password, role);
        setSuccess('Compte créé avec succès ! Vous pouvez maintenant vous connecter.');
        setMode('login');
        navigate('/login', { replace: true });
        resetForm();
      }
    } catch (err) {
      const detail = err?.response?.data?.detail;
      setError(typeof detail === 'string' ? detail : 'Une erreur est survenue. Vérifiez vos informations.');
    } finally {
      setLoading(false);
    }
  };

  // Bascule le mode ET l'URL, pour que /login et /register restent deux pages distinctes
  const toggleMode = () => {
    const newMode = mode === 'login' ? 'register' : 'login';
    setMode(newMode);
    navigate(newMode === 'register' ? '/register' : '/login', { replace: true });
    resetForm();
  };

  return (
    <div className="bg-grid" style={{ minHeight: 'calc(100vh - 80px)', display: 'flex', alignItems: 'center', justifyContent: 'center', padding: '2rem 1.5rem' }}>
      <div className="card" style={{ maxWidth: '440px', width: '100%', padding: '2.5rem' }}>
        <h2 style={{ fontSize: '1.75rem', fontWeight: 700, marginBottom: '0.5rem', textAlign: 'center' }}>
          {mode === 'login' ? 'Connexion' : 'Créer un compte'}
        </h2>
        <p style={{ color: 'var(--color-text-light)', marginBottom: '2rem', fontSize: '0.9rem', textAlign: 'center' }}>
          {mode === 'login'
            ? "Connectez-vous pour accéder à l'interface d'analyse."
            : "Rejoignez la plateforme Oocyte.Lab."}
        </p>

        {/* Alerts */}
        {error && (
          <div style={{ backgroundColor: 'rgba(255,77,79,0.08)', color: '#cf1322', border: '1px solid rgba(255,77,79,0.2)', padding: '0.75rem 1rem', borderRadius: 'var(--border-radius)', marginBottom: '1.25rem', fontSize: '0.875rem' }}>
            {error}
          </div>
        )}
        {success && (
          <div style={{ backgroundColor: 'rgba(0,192,127,0.08)', color: '#096947', border: '1px solid rgba(0,192,127,0.2)', padding: '0.75rem 1rem', borderRadius: 'var(--border-radius)', marginBottom: '1.25rem', fontSize: '0.875rem' }}>
            {success}
          </div>
        )}

        {/* Form */}
        <form onSubmit={handleSubmit} className="flex flex-col gap-4">

          {/* Username */}
          <div className="flex flex-col gap-2">
            <label style={{ fontSize: '0.875rem', fontWeight: 500 }}>Nom d'utilisateur</label>
            <div style={{ position: 'relative' }}>
              <span style={{ position: 'absolute', top: '50%', transform: 'translateY(-50%)', left: '0.875rem', color: 'var(--color-text-light)' }}>
                <User size={16} />
              </span>
              <input
                type="text" value={username} onChange={(e) => setUsername(e.target.value)}
                placeholder="ex: dr.dupont"
                style={{ width: '100%', padding: '0.75rem 1rem 0.75rem 2.5rem', borderRadius: 'var(--border-radius)', border: '1px solid var(--color-border)', fontFamily: 'var(--font-sans)', outline: 'none', fontSize: '0.9rem', backgroundColor: 'white' }}
                onFocus={e => e.target.style.borderColor='var(--color-primary)'}
                onBlur={e => e.target.style.borderColor='var(--color-border)'}
                required
              />
            </div>
          </div>

          {/* Email — register only */}
          {mode === 'register' && (
            <div className="flex flex-col gap-2">
              <label style={{ fontSize: '0.875rem', fontWeight: 500 }}>Adresse e-mail</label>
              <div style={{ position: 'relative' }}>
                <span style={{ position: 'absolute', top: '50%', transform: 'translateY(-50%)', left: '0.875rem', color: 'var(--color-text-light)' }}>
                  <Mail size={16} />
                </span>
                <input
                  type="email" value={email} onChange={(e) => setEmail(e.target.value)}
                  placeholder="ex: dupont@chu.fr"
                  style={{ width: '100%', padding: '0.75rem 1rem 0.75rem 2.5rem', borderRadius: 'var(--border-radius)', border: '1px solid var(--color-border)', fontFamily: 'var(--font-sans)', outline: 'none', fontSize: '0.9rem', backgroundColor: 'white' }}
                  onFocus={e => e.target.style.borderColor='var(--color-primary)'}
                  onBlur={e => e.target.style.borderColor='var(--color-border)'}
                  required
                />
              </div>
            </div>
          )}

          {/* Password */}
          <div className="flex flex-col gap-2">
            <label style={{ fontSize: '0.875rem', fontWeight: 500 }}>Mot de passe</label>
            <div style={{ position: 'relative' }}>
              <span style={{ position: 'absolute', top: '50%', transform: 'translateY(-50%)', left: '0.875rem', color: 'var(--color-text-light)' }}>
                <Lock size={16} />
              </span>
              <input
                type={showPwd ? 'text' : 'password'} value={password} onChange={(e) => setPassword(e.target.value)}
                placeholder={mode === 'register' ? 'Minimum 6 caractères' : '••••••••'}
                style={{ width: '100%', padding: '0.75rem 2.5rem 0.75rem 2.5rem', borderRadius: 'var(--border-radius)', border: '1px solid var(--color-border)', fontFamily: 'var(--font-sans)', outline: 'none', fontSize: '0.9rem', backgroundColor: 'white' }}
                onFocus={e => e.target.style.borderColor='var(--color-primary)'}
                onBlur={e => e.target.style.borderColor='var(--color-border)'}
                required
              />
              <button type="button" onClick={() => setShowPwd(!showPwd)}
                style={{ position: 'absolute', top: '50%', transform: 'translateY(-50%)', right: '0.875rem', background: 'none', border: 'none', cursor: 'pointer', color: 'var(--color-text-light)', padding: 0 }}>
                {showPwd ? <EyeOff size={16} /> : <Eye size={16} />}
              </button>
            </div>
          </div>

          {/* Role — register only */}
          {mode === 'register' && (
            <div className="flex flex-col gap-2">
              <label style={{ fontSize: '0.875rem', fontWeight: 500 }}>Rôle</label>
              <select value={role} onChange={(e) => setRole(e.target.value)}
                style={{ width: '100%', padding: '0.75rem 1rem', borderRadius: 'var(--border-radius)', border: '1px solid var(--color-border)', fontFamily: 'var(--font-sans)', outline: 'none', fontSize: '0.9rem', backgroundColor: 'white', cursor: 'pointer' }}>
                {ROLES.map(r => <option key={r.value} value={r.value}>{r.label}</option>)}
              </select>
            </div>
          )}

          <button type="submit" className="btn btn-primary" disabled={loading}
            style={{ width: '100%', marginTop: '0.5rem', padding: '0.875rem', fontSize: '0.9rem', justifyContent: 'center', gap: '0.5rem' }}>
            {loading ? 'Chargement...' : (mode === 'login' ? <>Se connecter <ArrowRight size={16} /></> : 'Créer mon compte')}
          </button>
        </form>

        <p style={{ textAlign: 'center', marginTop: '1.5rem', color: 'var(--color-text-light)', fontSize: '0.875rem' }}>
          {mode === 'login' ? "Pas encore de compte ? " : "Déjà inscrit ? "}
          <button onClick={toggleMode}
            style={{ background: 'none', border: 'none', color: 'var(--color-primary)', cursor: 'pointer', fontWeight: 600, fontSize: '0.875rem', padding: 0 }}>
            {mode === 'login' ? "S'inscrire" : "Se connecter"}
          </button>
        </p>

      </div>
    </div>
  );
};

export default Login;