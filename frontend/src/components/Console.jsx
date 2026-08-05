import React, { useState, useEffect, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { useNavigate } from 'react-router-dom';
import { Upload, FileDown, CheckCircle } from 'lucide-react';
import { predict, downloadReport } from '../api/apiClient';

const Console = () => {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const navigate = useNavigate();

  // Redirect to login if no token
  useEffect(() => {
    const token = localStorage.getItem('access_token');
    if (!token) {
      navigate('/login');
    }
  }, [navigate]);

  const onDrop = useCallback(async (acceptedFiles) => {
    const selectedFile = acceptedFiles[0];
    if (selectedFile) {
      setFile(Object.assign(selectedFile, {
        preview: URL.createObjectURL(selectedFile)
      }));
      
      setLoading(true);
      try {
        const prediction = await predict(selectedFile);
        setResult(prediction);
      } catch (error) {
        console.error("Analysis failed", error);
        alert("L'analyse a échoué. Assurez-vous d'être bien connecté (token valide).");
        if (error.response && error.response.status === 401) {
           navigate('/login');
        }
      } finally {
        setLoading(false);
      }
    }
  }, [navigate]);

  const { getRootProps, getInputProps, isDragActive } = useDropzone({
    onDrop,
    accept: {
      'image/jpeg': [],
      'image/png': [],
      'image/tiff': []
    },
    multiple: false
  });

  const handleDownload = () => {
    if (result && result.analysis_id) {
      downloadReport(result.analysis_id);
    }
  };

  return (
    <div className="bg-grid" style={{ minHeight: 'calc(100vh - 80px)', padding: '2rem 0' }}>
      <div className="container">
        
        <div className="console-grid">
          {/* Left Column: Upload / Segmentation */}
          <div className="card" style={{ height: '100%', display: 'flex', flexDirection: 'column' }}>
            <div style={{ marginBottom: '1.5rem' }}>
              <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: 'var(--color-primary)', marginBottom: '0.25rem' }}>A · /predict</div>
              <h2 style={{ fontSize: '1.25rem', letterSpacing: '1px' }}>SEGMENTATION</h2>
            </div>

            <div style={{ flex: 1, display: 'flex', flexDirection: 'column' }}>
              {!file ? (
                <div {...getRootProps()} className={`dropzone ${isDragActive ? 'active' : ''}`} style={{ flex: 1 }}>
                  <input {...getInputProps()} />
                  <div style={{ backgroundColor: '#111', padding: '1rem', borderRadius: '50%', marginBottom: '1rem', border: '1px solid #333' }}>
                    <Upload size={24} color="var(--color-primary)" />
                  </div>
                  <p style={{ marginBottom: '0.5rem', fontWeight: 500, color: 'white' }}>Déposer une image d'ovocyte</p>
                  <p style={{ fontSize: '0.875rem', fontFamily: 'var(--font-mono)', marginBottom: '1.5rem' }}>JPG · PNG · TIFF — 512×512 recommandé</p>
                  <div style={{ color: 'var(--color-primary)', fontFamily: 'var(--font-mono)', fontSize: '0.875rem' }}>CLIQUER OU DRAG & DROP</div>
                </div>
              ) : (
                <div style={{ flex: 1, position: 'relative', backgroundColor: 'var(--color-bg-dark)', borderRadius: 'var(--border-radius-lg)', overflow: 'hidden', display: 'flex', alignItems: 'center', justifyContent: 'center' }}>
                  {/* Result Image or Original Image while loading */}
                  <img 
                    src={result?.mask_overlay_base64 ? `data:image/png;base64,${result.mask_overlay_base64}` : file.preview} 
                    alt="Oocyte" 
                    style={{ maxWidth: '100%', maxHeight: '500px', opacity: loading ? 0.5 : 1, transition: 'opacity 0.3s' }} 
                  />
                  
                  {loading && (
                    <div style={{ position: 'absolute', top: '50%', left: '50%', transform: 'translate(-50%, -50%)', display: 'flex', flexDirection: 'column', alignItems: 'center', gap: '1rem' }}>
                      <div className="loader"></div>
                      <div style={{ color: 'white', fontFamily: 'var(--font-mono)', fontSize: '0.875rem' }}>Analyse en cours...</div>
                    </div>
                  )}
                </div>
              )}
            </div>
            
            {/* Legend */}
            {result && !loading && (
               <div className="flex gap-4" style={{ marginTop: '1.5rem', fontSize: '0.875rem', fontFamily: 'var(--font-mono)', flexWrap: 'wrap' }}>
                 <div className="flex items-center gap-2"><span style={{width: 12, height: 12, borderRadius: '50%', backgroundColor: '#ff0000'}}></span> ooplasme</div>
                 <div className="flex items-center gap-2"><span style={{width: 12, height: 12, borderRadius: '50%', backgroundColor: '#0000ff'}}></span> zona pellucida</div>
                 <div className="flex items-center gap-2"><span style={{width: 12, height: 12, borderRadius: '50%', backgroundColor: '#00ff00'}}></span> PVS</div>
                 <div className="flex items-center gap-2"><span style={{width: 12, height: 12, borderRadius: '50%', backgroundColor: '#ffff00'}}></span> corps polaire</div>
               </div>
            )}
          </div>

          {/* Right Column: Results */}
          <div className="flex flex-col gap-6">
            
            {/* Morphometry */}
            <div className="card">
              <div style={{ marginBottom: '1.5rem' }}>
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: 'var(--color-primary)', marginBottom: '0.25rem' }}>B · /measure</div>
                <h2 style={{ fontSize: '1.25rem', letterSpacing: '1px' }}>MORPHOMÉTRIE</h2>
              </div>
              
              {!result && !loading && (
                <div className="flex items-center gap-2" style={{ fontFamily: 'var(--font-mono)', color: 'var(--color-text-light)', fontSize: '0.875rem' }}>
                  <div style={{width: 6, height: 6, borderRadius: '50%', backgroundColor: 'var(--color-primary)'}}></div> En attente d'un échantillon.
                </div>
              )}
              
              {loading && <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.875rem' }}>Calcul...</div>}

              {result && !loading && (
                <div className="flex flex-col gap-4">
                  <div className="flex justify-between items-center" style={{ borderBottom: '1px solid var(--color-border)', paddingBottom: '0.5rem' }}>
                    <span style={{ color: 'var(--color-text-light)' }}>Épaisseur ZP</span>
                    <span className="font-mono">{result.measures.zp_thickness_um !== null ? result.measures.zp_thickness_um.toFixed(2) : (result.measures.zp_thickness_px + ' px')} {result.measures.zp_thickness_um !== null ? 'µm' : ''}</span>
                  </div>
                  <div className="flex justify-between items-center" style={{ borderBottom: '1px solid var(--color-border)', paddingBottom: '0.5rem' }}>
                    <span style={{ color: 'var(--color-text-light)' }}>Largeur PVS</span>
                    <span className="font-mono">{result.measures.pvs_thickness_um !== null ? result.measures.pvs_thickness_um.toFixed(2) : (result.measures.pvs_thickness_px + ' px')} {result.measures.pvs_thickness_um !== null ? 'µm' : ''}</span>
                  </div>
                  <div className="flex justify-between items-center" style={{ borderBottom: '1px solid var(--color-border)', paddingBottom: '0.5rem' }}>
                    <span style={{ color: 'var(--color-text-light)' }}>Diamètre Ovocyte</span>
                    <span className="font-mono">{result.measures.diameter_oocyte_um !== null ? result.measures.diameter_oocyte_um.toFixed(2) : (result.measures.diameter_oocyte_px + ' px')} {result.measures.diameter_oocyte_um !== null ? 'µm' : ''}</span>
                  </div>
                  <div className="flex justify-between items-center">
                    <span style={{ color: 'var(--color-text-light)' }}>Cytoplasme</span>
                    <span className="font-mono">{result.class_stats && result.class_stats['cytoplasme'] ? result.class_stats['cytoplasme'].pixels : '-'} px²</span>
                  </div>
                </div>
              )}
            </div>

            {/* Quality Score */}
            <div className="card">
              <div style={{ marginBottom: '1.5rem' }}>
                <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.75rem', color: 'var(--color-primary)', marginBottom: '0.25rem' }}>C · /rules</div>
                <h2 style={{ fontSize: '1.25rem', letterSpacing: '1px' }}>SCORE QUALITÉ</h2>
              </div>
              
              {!result && !loading && (
                <div className="flex items-center gap-2" style={{ fontFamily: 'var(--font-mono)', color: 'var(--color-text-light)', fontSize: '0.875rem' }}>
                  <div style={{width: 6, height: 6, borderRadius: '50%', backgroundColor: 'var(--color-primary)'}}></div> En attente d'un échantillon.
                </div>
              )}

              {loading && <div style={{ fontFamily: 'var(--font-mono)', fontSize: '0.875rem' }}>Évaluation...</div>}

              {result && !loading && (
                <div className="flex flex-col gap-4">
                  <div className="flex justify-between items-center">
                    <span style={{ fontSize: '2rem', fontWeight: 'bold', color: 'var(--color-primary)' }}>{result.quality?.score ? result.quality.score.toFixed(1) : '-'}/10</span>
                    <div className="flex items-center gap-2" style={{ backgroundColor: 'rgba(0, 192, 127, 0.1)', color: 'var(--color-primary)', padding: '0.5rem 1rem', borderRadius: '50px', fontSize: '0.875rem', fontWeight: 600 }}>
                      <CheckCircle size={16} />
                      {result.quality?.status || 'Terminé'}
                    </div>
                  </div>
                  <button onClick={handleDownload} className="btn btn-outline" style={{ width: '100%', marginTop: '1rem' }}>
                    <FileDown size={18} /> Télécharger le rapport PDF
                  </button>
                  <button onClick={() => { setFile(null); setResult(null); }} className="btn btn-outline" style={{ width: '100%', border: 'none', textDecoration: 'underline' }}>
                    Nouvelle analyse
                  </button>
                </div>
              )}
            </div>
            
          </div>
        </div>

      </div>
    </div>
  );
};

export default Console;
