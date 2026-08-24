import React from 'react';
import { Link } from 'react-router-dom';
import { ArrowRight } from 'lucide-react';

const Home = () => {
  // Détermine si l'utilisateur est déjà connecté (token JWT présent)
  const isLoggedIn = !!localStorage.getItem('access_token');

  return (
    <div className="bg-grid" style={{ minHeight: 'calc(100vh - 80px)', display: 'flex', alignItems: 'center' }}>
      <div className="container" style={{ padding: '2rem 1.5rem' }}>
        <div style={{ display: 'grid', gridTemplateColumns: '1.2fr 1fr', gap: '2rem', alignItems: 'center' }}>
          
          {/* Left Column - Text content */}
          <div className="flex flex-col" style={{ textAlign: 'left' }}>
            <div style={{ display: 'inline-block', padding: '0.25rem 1rem', borderRadius: '50px', border: '1px solid var(--color-primary)', backgroundColor: 'rgba(0, 192, 127, 0.05)', color: 'var(--color-primary)', fontSize: '0.75rem', fontFamily: 'var(--font-mono)', marginBottom: '1.5rem', alignSelf: 'flex-start' }}>
              • UNet++ • v1.0 • pipeline clinique
            </div>

            <h1 style={{ fontSize: '3.2rem', letterSpacing: '-0.02em', marginBottom: '1rem', lineHeight: '1.1' }}>
              Segmentez, mesurez<br/>et rapportez chaque<br/>
              <span className="text-primary">ovocyte</span> — en un flux.
            </h1>

            <p style={{ fontSize: '1.1rem', color: 'var(--color-text-light)', marginBottom: '2rem', maxWidth: '550px', lineHeight: '1.5' }}>
              Oocyte.Lab enchaîne l'inférence UNet++, la morphométrie multi-classes ( zone pellucide, Espace Périvitellin, corps polaire, Ooplasme) et la génération d'un rapport signé, directement depuis votre navigateur.
            </p>

            <div className="flex items-center gap-4" style={{ marginBottom: '4rem' }}>
              {isLoggedIn ? (
                <Link to="/console" className="btn btn-primary" style={{ padding: '1rem 2rem', fontSize: '1rem' }}>
                  Lancer une analyse <ArrowRight size={20} />
                </Link>
              ) : (
                <Link to="/login" className="btn btn-primary" style={{ padding: '1rem 2rem', fontSize: '1rem' }}>
                  Se connecter <ArrowRight size={20} />
                </Link>
              )}
            </div>

            <div className="flex gap-8">
              <div className="flex flex-col" style={{ textAlign: 'left' }}>
                <div style={{ color: 'var(--color-primary)', fontSize: '1.5rem', fontFamily: 'var(--font-mono)', marginBottom: '0.25rem' }}>{'<'} 1.2 s</div>
                <div style={{ color: 'var(--color-text-light)', fontSize: '0.875rem' }}>inférence UNet++</div>
              </div>
              <div className="flex flex-col" style={{ textAlign: 'left' }}>
                <div style={{ color: 'var(--color-primary)', fontSize: '1.5rem', fontFamily: 'var(--font-mono)', marginBottom: '0.25rem' }}>8 mesures</div>
                <div style={{ color: 'var(--color-text-light)', fontSize: '0.875rem' }}>morphométrie clinique</div>
              </div>
              <div className="flex flex-col" style={{ textAlign: 'left' }}>
                <div style={{ color: 'var(--color-primary)', fontSize: '1.5rem', fontFamily: 'var(--font-mono)', marginBottom: '0.25rem' }}>PDF signé</div>
                <div style={{ color: 'var(--color-text-light)', fontSize: '0.875rem' }}>rapport ICSI prêt</div>
              </div>
            </div>
          </div>
          
          {/* Right Column - Graphic */}
          <div style={{ position: 'relative', display: 'flex', justifyContent: 'flex-end' }}>
            <div className="card" style={{ width: '100%', maxWidth: '550px', aspectRatio: '1/1', position: 'relative', overflow: 'hidden', padding: '2rem' }}>
               {/* Decorative Graphic mimicking the screenshot */}
               <div style={{ position: 'absolute', top: '1.5rem', left: '1.5rem', fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: 'var(--color-text-light)' }}>SAMPLE #041 · MATURE</div>
               <div style={{ position: 'absolute', top: '1.5rem', right: '1.5rem', fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: 'var(--color-primary)' }}>• LIVE</div>
               
               <div style={{ position: 'absolute', bottom: '1.5rem', left: '1.5rem', fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: 'var(--color-text-light)' }}>SCORE 8.5/10</div>
               <div style={{ position: 'absolute', bottom: '1.5rem', right: '1.5rem', fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: 'var(--color-text-light)' }}>ELIGIBLE ICSI</div>
               
               {/* Graphic Content */}
               <div style={{ width: '100%', height: '100%', display: 'flex', alignItems: 'center', justifyContent: 'center', position: 'relative' }}>
                  {/* Grid Lines */}
                  <div style={{ position: 'absolute', width: '100%', height: '1px', backgroundColor: 'var(--color-border)' }}></div>
                  <div style={{ position: 'absolute', width: '1px', height: '100%', backgroundColor: 'var(--color-border)' }}></div>
                  
                  {/* Outer circle (dashed) */}
                  <div style={{ position: 'absolute', width: '85%', height: '85%', border: '1px dashed var(--color-primary)', borderRadius: '50%', opacity: 0.3 }}></div>
                  
                  {/* ZP Circle (Blueish/Teal) */}
                  <div style={{ position: 'absolute', width: '65%', height: '65%', border: '12px solid #5abfb1', borderRadius: '50%' }}></div>
                  
                  {/* PVS Gap (transparent, just padding) */}
                  
                  {/* Cytoplasm (Greenish gradient) */}
                  <div style={{ position: 'absolute', width: '52%', height: '52%', background: 'radial-gradient(circle, #7bdcb5 0%, #46a782 100%)', borderRadius: '50%', boxShadow: '0 10px 25px rgba(0,0,0,0.1)' }}></div>
                  
                  {/* Polar Body (Orange) */}
                  <div style={{ position: 'absolute', width: '10%', height: '10%', backgroundColor: '#e69022', borderRadius: '50%', top: '30%', right: '28%', boxShadow: 'inset -2px -2px 6px rgba(0,0,0,0.3)', border: '1px solid #c97510' }}></div>
                  
                  {/* Measurements text */}
                  <div style={{ position: 'absolute', left: '15%', fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: 'var(--color-text-main)', display: 'flex', alignItems: 'center' }}>
                    ZP 16 µm
                  </div>
                  
                  <div style={{ position: 'absolute', right: '20%', fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: 'var(--color-text-main)' }}>
                    ⌀ 118 µm
                  </div>
                  
                  {/* Horizontal measurement bar */}
                  <div style={{ position: 'absolute', width: '100%', height: '20px', background: 'linear-gradient(90deg, transparent 0%, rgba(0, 192, 127, 0.2) 50%, transparent 100%)', zIndex: 1 }}></div>
               </div>
            </div>
          </div>
          
        </div>
      </div>
    </div>
  );
};

export default Home;