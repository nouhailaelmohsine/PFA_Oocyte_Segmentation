import React, { useState, useEffect, useCallback } from 'react';
import { useDropzone } from 'react-dropzone';
import { useNavigate } from 'react-router-dom';
import { Upload, FileDown, CheckCircle } from 'lucide-react';
import { predict, downloadReport } from '../api/apiClient';

const Console = () => {
  const [file, setFile] = useState(null);
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);

  // Calibration du microscope : µm / pixel
  const [pixelSizeUm, setPixelSizeUm] = useState('');
  const [calibrationError, setCalibrationError] = useState('');
  const [analysisError, setAnalysisError] = useState('');
  const navigate = useNavigate();

  // ============================================================
  // Vérification du token
  // ============================================================

  useEffect(() => {
    const token = localStorage.getItem('access_token');

    if (!token) {
      navigate('/login');
    }
  }, [navigate]);

  // ============================================================
  // Analyse de l'image
  // ============================================================

  const onDrop = useCallback(
    async (acceptedFiles) => {
      const selectedFile = acceptedFiles[0];

      if (!selectedFile) {
        return;
      }
      setAnalysisError('');
      // Vérifier la calibration
      const calibration = Number(pixelSizeUm);

      if (!pixelSizeUm || Number.isNaN(calibration) || calibration <= 0) {
        setCalibrationError(
          "Veuillez renseigner la calibration du microscope avant d'analyser l'image. Exemple : 0.75 µm/pixel"
        );
        return;
      }

      // Calibration correcte → supprimer le message
      setCalibrationError('');   

      // Stocker l'image
      const fileWithPreview = Object.assign(selectedFile, {
        preview: URL.createObjectURL(selectedFile),
      });

      setFile(fileWithPreview);
      setResult(null);
      setLoading(true);

      try {
        // Envoi de l'image + calibration au backend
        const prediction = await predict(
          selectedFile,
          calibration
        );

        setResult(prediction);

      } catch (error) {
        console.error('Analysis failed:', error);

        if (error.response?.status === 401) {
          setAnalysisError(
             "Votre session a expiré. Veuillez vous reconnecter."
          );

          setTimeout(() => {
            navigate('/login');
          }, 2000);

        } else if (error.response?.data?.detail) {
          setAnalysisError(
             `L'analyse a échoué : ${error.response.data.detail}`
          );

        } else {
          setAnalysisError(
             "L'analyse a échoué. Vérifiez que le backend est bien démarré."
          );
       }

      } finally {
        setLoading(false);
      }
    },
    [navigate, pixelSizeUm]
  );

  // ============================================================
  // Dropzone
  // ============================================================

  const {
    getRootProps,
    getInputProps,
    isDragActive,
  } = useDropzone({
    onDrop,
    accept: {
      'image/jpeg': [],
      'image/png': [],
      'image/tiff': [],
    },
    multiple: false,
  });

  // ============================================================
  // Téléchargement du rapport
  // ============================================================

  const handleDownload = () => {
    if (result?.analysis_id) {
      downloadReport(result.analysis_id);
    }
  };

  // ============================================================
  // Nouvelle analyse
  // ============================================================

  const handleNewAnalysis = () => {
    if (file?.preview) {
      URL.revokeObjectURL(file.preview);
    }

    setFile(null);
    setResult(null);
  };

  // ============================================================
  // Helpers affichage
  // ============================================================

  const formatMeasure = (umValue, pxValue) => {
    if (umValue !== null && umValue !== undefined) {
      return `${Number(umValue).toFixed(2)} µm`;
    }

    if (pxValue !== null && pxValue !== undefined) {
      return `${Number(pxValue).toFixed(2)} px`;
    }

    return '-';
  };

  const formatConfidence = (confidence) => {
    if (
      confidence === null ||
      confidence === undefined
    ) {
      return '-';
    }

    // Ton backend renvoie actuellement 0.0 -> 0.95
    // donc on convertit en pourcentage.
    return `${(Number(confidence) * 100).toFixed(1)} %`;
  };

  // ============================================================
  // Interface
  // ============================================================

  return (
    <div
      className="bg-grid"
      style={{
        minHeight: 'calc(100vh - 80px)',
        padding: '2rem 0',
      }}
    >
      <div className="container">

        <div className="console-grid">

          {/* ================================================== */}
          {/* COLONNE GAUCHE                                    */}
          {/* ================================================== */}

          <div
            className="card"
            style={{
              height: '100%',
              display: 'flex',
              flexDirection: 'column',
            }}
          >

            {/* Titre */}
            <div style={{ marginBottom: '1.5rem' }}>

              <div
                style={{
                  fontFamily: 'var(--font-mono)',
                  fontSize: '0.75rem',
                  color: 'var(--color-primary)',
                  marginBottom: '0.25rem',
                }}
              >
                A · /predict
              </div>

              <h2
                style={{
                  fontSize: '1.25rem',
                  letterSpacing: '1px',
                }}
              >
                SEGMENTATION
              </h2>

            </div>

            {/* ================================================== */}
            {/* CALIBRATION                                        */}
            {/* ================================================== */}

            <div
              style={{
                marginBottom: '1.5rem',
                padding: '1rem',
                border: '1px solid var(--color-border)',
                borderRadius: 'var(--border-radius-lg)',
                backgroundColor: 'rgba(255,255,255,0.02)',
              }}
            >

              <label
                style={{
                  display: 'block',
                  marginBottom: '0.6rem',
                  fontWeight: 600,
                }}
              >
                Calibration du microscope
              </label>

              <div
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: '0.75rem',
                }}
              >

                <input
                  type="number"
                  min="0"
                  step="0.001"
                  value={pixelSizeUm}
                  onChange={(e) =>
                    setPixelSizeUm(e.target.value)
                  }
                  placeholder="Ex : 0.75"
                  disabled={loading}
                  style={{
                    width: '160px',
                    padding: '0.7rem',
                    borderRadius: '6px',
                    border: '1px solid var(--color-border)',
                    backgroundColor: '#111',
                    color: 'white',
                    fontFamily: 'var(--font-mono)',
                  }}
                />

                <span
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.875rem',
                  }}
                >
                  µm / pixel
                </span>

              </div>

              <div
                style={{
                  marginTop: '0.6rem',
                  fontSize: '0.75rem',
                  color: 'var(--color-text-light)',
                  lineHeight: '1.5',
                }}
              >
                Entrez la calibration correspondant au
                microscope utilisé pour cette image.
                <br />
                Exemple : <strong>0.75 µm/pixel</strong>
              </div>
              {calibrationError && (
                <div
                  style={{
                    marginTop: '0.75rem',
                    padding: '0.75rem',
                    borderRadius: '6px',
                    border: '1px solid rgba(255, 80, 80, 0.4)',
                    backgroundColor: 'rgba(255, 80, 80, 0.08)',
                    color: '#ff6b6b',
                    fontSize: '0.8rem',
                    fontFamily: 'var(--font-mono)',
                    lineHeight: '1.5',
                  }}
              >
               ⚠ {calibrationError}
              </div>
            )}
            {analysisError && (
              <div
                style={{
                  marginTop: '0.75rem',
                  padding: '0.75rem',
                  borderRadius: '6px',
                  border: '1px solid rgba(255, 80, 80, 0.4)',
                  backgroundColor: 'rgba(255, 80, 80, 0.08)',
                  color: '#ff6b6b',
                  fontSize: '0.8rem',
                  fontFamily: 'var(--font-mono)',
                  lineHeight: '1.5',
               }}
               >
                  ⚠ {analysisError}
               </div>
            )}
            </div>

            {/* ================================================== */}
            {/* UPLOAD / IMAGE                                    */}
            {/* ================================================== */}

            <div
              style={{
                flex: 1,
                display: 'flex',
                flexDirection: 'column',
              }}
            >

              {!file ? (

                <div
                  {...getRootProps()}
                  className={`dropzone ${
                    isDragActive ? 'active' : ''
                  }`}
                  style={{
                    flex: 1,
                    minHeight: '350px',
                  }}
                >

                  <input {...getInputProps()} />

                  <div
                    style={{
                      backgroundColor: '#111',
                      padding: '1rem',
                      borderRadius: '50%',
                      marginBottom: '1rem',
                      border: '1px solid #333',
                    }}
                  >
                    <Upload
                      size={24}
                      color="var(--color-primary)"
                    />
                  </div>

                  <p
                    style={{
                      marginBottom: '0.5rem',
                      fontWeight: 500,
                      color: 'white',
                    }}
                  >
                    Déposer une image d'ovocyte
                  </p>

                  <p
                    style={{
                      fontSize: '0.875rem',
                      fontFamily: 'var(--font-mono)',
                      marginBottom: '1.5rem',
                    }}
                  >
                    JPG · PNG · TIFF — 512×512 recommandé
                  </p>

                  <div
                    style={{
                      color: 'var(--color-primary)',
                      fontFamily: 'var(--font-mono)',
                      fontSize: '0.875rem',
                    }}
                  >
                    CLIQUER OU DRAG & DROP
                  </div>

                </div>

              ) : (

                <div
                  style={{
                    flex: 1,
                    minHeight: '350px',
                    position: 'relative',
                    backgroundColor: 'var(--color-bg-dark)',
                    borderRadius: 'var(--border-radius-lg)',
                    overflow: 'hidden',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                  }}
                >

                  <img
                    src={
                      result?.mask_overlay_base64
                        ? `data:image/png;base64,${result.mask_overlay_base64}`
                        : file.preview
                    }
                    alt="Oocyte"
                    style={{
                      maxWidth: '100%',
                      maxHeight: '500px',
                      opacity: loading ? 0.5 : 1,
                      transition: 'opacity 0.3s',
                    }}
                  />

                  {loading && (

                    <div
                      style={{
                        position: 'absolute',
                        top: '50%',
                        left: '50%',
                        transform: 'translate(-50%, -50%)',
                        display: 'flex',
                        flexDirection: 'column',
                        alignItems: 'center',
                        gap: '1rem',
                      }}
                    >

                      <div className="loader"></div>

                      <div
                        style={{
                          color: 'white',
                          fontFamily: 'var(--font-mono)',
                          fontSize: '0.875rem',
                        }}
                      >
                        Analyse en cours...
                      </div>

                    </div>

                  )}

                </div>

              )}

            </div>

            {/* ================================================== */}
            {/* LEGENDE                                           */}
            {/* ================================================== */}

            {result && !loading && (

              <div
                className="flex gap-4"
                style={{
                  marginTop: '1.5rem',
                  fontSize: '0.875rem',
                  fontFamily: 'var(--font-mono)',
                  flexWrap: 'wrap',
                }}
              >

                <div className="flex items-center gap-2">
                  <span
                    style={{
                      width: 12,
                      height: 12,
                      borderRadius: '50%',
                      backgroundColor: '#ff0000',
                    }}
                  ></span>
                  Ooplasme
                </div>

                <div className="flex items-center gap-2">
                  <span
                    style={{
                      width: 12,
                      height: 12,
                      borderRadius: '50%',
                      backgroundColor: '#0000ff',
                    }}
                  ></span>
                  Zona pellucida
                </div>

                <div className="flex items-center gap-2">
                  <span
                    style={{
                      width: 12,
                      height: 12,
                      borderRadius: '50%',
                      backgroundColor: '#00ff00',
                    }}
                  ></span>
                  PVS
                </div>

                <div className="flex items-center gap-2">
                  <span
                    style={{
                      width: 12,
                      height: 12,
                      borderRadius: '50%',
                      backgroundColor: '#ffff00',
                    }}
                  ></span>
                  Corps polaire
                </div>

              </div>

            )}

          </div>


          {/* ================================================== */}
          {/* COLONNE DROITE                                    */}
          {/* ================================================== */}

          <div className="flex flex-col gap-6">

            {/* ================================================== */}
            {/* MORPHOMETRIE                                      */}
            {/* ================================================== */}

            <div className="card">

              <div style={{ marginBottom: '1.5rem' }}>

                <div
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.75rem',
                    color: 'var(--color-primary)',
                    marginBottom: '0.25rem',
                  }}
                >
                  B · /measure
                </div>

                <h2
                  style={{
                    fontSize: '1.25rem',
                    letterSpacing: '1px',
                  }}
                >
                  MORPHOMÉTRIE
                </h2>

              </div>

              {!result && !loading && (

                <div
                  className="flex items-center gap-2"
                  style={{
                    fontFamily: 'var(--font-mono)',
                    color: 'var(--color-text-light)',
                    fontSize: '0.875rem',
                  }}
                >
                  <div
                    style={{
                      width: 6,
                      height: 6,
                      borderRadius: '50%',
                      backgroundColor: 'var(--color-primary)',
                    }}
                  ></div>

                  En attente d'un échantillon.
                </div>

              )}

              {loading && (

                <div
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.875rem',
                  }}
                >
                  Calcul...
                </div>

              )}

              {result && !loading && (

                <div className="flex flex-col gap-4">

                  <div
                    className="flex justify-between items-center"
                    style={{
                      borderBottom: '1px solid var(--color-border)',
                      paddingBottom: '0.5rem',
                    }}
                  >
                    <span
                      style={{
                        color: 'var(--color-text-light)',
                      }}
                    >
                      Épaisseur ZP
                    </span>

                    <span className="font-mono">
                      {formatMeasure(
                        result.measures?.zp_thickness_um,
                        result.measures?.zp_thickness_px
                      )}
                    </span>
                  </div>

                  <div
                    className="flex justify-between items-center"
                    style={{
                      borderBottom: '1px solid var(--color-border)',
                      paddingBottom: '0.5rem',
                    }}
                  >
                    <span
                      style={{
                        color: 'var(--color-text-light)',
                      }}
                    >
                      Largeur PVS
                    </span>

                    <span className="font-mono">
                      {formatMeasure(
                        result.measures?.pvs_thickness_um,
                        result.measures?.pvs_thickness_px
                      )}
                    </span>
                  </div>

                  <div
                    className="flex justify-between items-center"
                    style={{
                      borderBottom: '1px solid var(--color-border)',
                      paddingBottom: '0.5rem',
                    }}
                  >
                    <span
                      style={{
                        color: 'var(--color-text-light)',
                      }}
                    >
                      Diamètre Ovocyte
                    </span>

                    <span className="font-mono">
                      {formatMeasure(
                        result.measures?.diameter_oocyte_um,
                        result.measures?.diameter_oocyte_px
                      )}
                    </span>
                  </div>

                  <div
                    className="flex justify-between items-center"
                  >
                    <span
                      style={{
                        color: 'var(--color-text-light)',
                      }}
                    >
                      Diamètre Ooplasme
                    </span>

                    <span className="font-mono">
                      {formatMeasure(
                        result.measures?.diameter_ooplasme_um,
                        result.measures?.diameter_ooplasme_px
                      )}
                    </span>
                  </div>

                  <div
                    className="flex justify-between items-center"
                  >
                    <span
                      style={{
                        color: 'var(--color-text-light)',
                      }}
                    >
                      Diamètre Corps polaire
                    </span>

                    <span className="font-mono">
                      {formatMeasure(
                        result.measures?.diameter_pbi_um,
                        result.measures?.diameter_pbi_px
                      )}
                    </span>
                  </div>

                </div>

              )}

            </div>


            {/* ================================================== */}
            {/* SCORE + CLASSIFICATION                             */}
            {/* ================================================== */}

            <div className="card">

              <div style={{ marginBottom: '1.5rem' }}>

                <div
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.75rem',
                    color: 'var(--color-primary)',
                    marginBottom: '0.25rem',
                  }}
                >
                  C · /rules
                </div>

                <h2
                  style={{
                    fontSize: '1.25rem',
                    letterSpacing: '1px',
                  }}
                >
                  SCORE QUALITÉ
                </h2>

              </div>

              {!result && !loading && (

                <div
                  className="flex items-center gap-2"
                  style={{
                    fontFamily: 'var(--font-mono)',
                    color: 'var(--color-text-light)',
                    fontSize: '0.875rem',
                  }}
                >
                  <div
                    style={{
                      width: 6,
                      height: 6,
                      borderRadius: '50%',
                      backgroundColor: 'var(--color-primary)',
                    }}
                  ></div>

                  En attente d'un échantillon.
                </div>

              )}

              {loading && (

                <div
                  style={{
                    fontFamily: 'var(--font-mono)',
                    fontSize: '0.875rem',
                  }}
                >
                  Évaluation...
                </div>

              )}

              {result && !loading && (

                <div className="flex flex-col gap-4">

                  {/* SCORE */}

                  <div className="flex justify-between items-center">

                    <span
                      style={{
                        fontSize: '2rem',
                        fontWeight: 'bold',
                        color: 'var(--color-primary)',
                      }}
                    >
                      {result.quality?.score !== null &&
                      result.quality?.score !== undefined
                        ? Number(result.quality.score).toFixed(1)
                        : '-'}
                      /10
                    </span>

                    <div
                      className="flex items-center gap-2"
                      style={{
                        backgroundColor:
                          'rgba(0,192,127,0.1)',
                        color: 'var(--color-primary)',
                        padding: '0.5rem 1rem',
                        borderRadius: '50px',
                        fontSize: '0.875rem',
                        fontWeight: 600,
                      }}
                    >
                      <CheckCircle size={16} />

                      {result.quality?.status || 'Terminé'}
                    </div>

                  </div>

                  <hr
                    style={{
                      margin: '15px 0',
                      borderColor: '#333',
                    }}
                  />

                  {/* CLASSIFICATION */}

                  <div className="flex flex-col gap-3">

                    <div className="flex justify-between">

                      <span
                        style={{
                          color: 'var(--color-text-light)',
                        }}
                      >
                        Classification
                      </span>

                      <strong>
                        {result.classification?.classification ||
                          '-'}
                      </strong>

                    </div>

                    <div className="flex justify-between">

                      <span
                        style={{
                          color: 'var(--color-text-light)',
                        }}
                      >
                        Confiance
                      </span>

                      <strong>
                        {formatConfidence(
                          result.classification?.confidence
                        )}
                      </strong>

                    </div>

                    <div>

                      <span
                        style={{
                          color: 'var(--color-text-light)',
                          fontSize: '0.9rem',
                        }}
                      >
                        {result.classification?.reason ||
                          'Aucune information supplémentaire.'}
                      </span>

                    </div>

                  </div>

                  {/* RECOMMANDATION */}

                  {result.quality?.recommendation && (

                    <div
                      style={{
                        marginTop: '0.5rem',
                        padding: '0.75rem',
                        borderRadius: '6px',
                        backgroundColor: 'rgba(255,255,255,0.03)',
                        fontSize: '0.875rem',
                      }}
                    >
                      <strong>Recommandation : </strong>
                      {result.quality.recommendation}
                    </div>

                  )}

                  {/* TELECHARGEMENT */}

                  <button
                    onClick={handleDownload}
                    className="btn btn-outline"
                    style={{
                      width: '100%',
                      marginTop: '1rem',
                    }}
                  >
                    <FileDown size={18} />
                    Télécharger le rapport PDF
                  </button>

                  {/* NOUVELLE ANALYSE */}

                  <button
                    onClick={handleNewAnalysis}
                    className="btn btn-outline"
                    style={{
                      width: '100%',
                      border: 'none',
                      textDecoration: 'underline',
                    }}
                  >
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