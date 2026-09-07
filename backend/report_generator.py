"""
report_generator.py
=========================================================
Génère un rapport PDF d'analyse d'ovocyte à partir des mesures
morphométriques, du score de qualité et de la classification.

⚠️ Correctifs :
  - La cellule "Justification" (classification) est enveloppée dans un
    Paragraph, sinon ReportLab ne fait pas de retour à la ligne dans
    une cellule de Table et le texte déborde/tronque silencieusement.
  - Ajout d'une liste "Anomalies détectées" sous le score de qualité,
    à partir de quality["anomalies"] (calculée par quality_score.py) :
    justifie pourquoi le score n'est pas plus haut, avec un écart
    chiffré par critère.
"""

import io
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image as RLImage,
    ListFlowable,
    ListItem,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


def generate_pdf_report(
    output_path,
    image_bytes,
    measures: dict,
    quality: dict,
    class_stats: dict,
    patient_id: str = None,
    clinician_name: str = None,
    classification: dict = None,
):
    """
    Crée le rapport PDF et l'écrit dans output_path.

    Parameters
    ----------
    image_bytes : bytes
        Image overlay/mask au format PNG.

    measures : dict
        Mesures morphométriques de l'ovocyte.

    quality : dict
        Résultat du score de qualité. Peut contenir "anomalies"
        (liste de str) pour justifier le score.

    class_stats : dict
        Statistiques des classes de segmentation.

    patient_id : str, optional
        Identifiant du patient.

    clinician_name : str, optional
        Nom du clinicien/biologiste.

    classification : dict, optional
        Classification automatique de l'ovocyte.
        Exemple :
        {
            "classification": "MII",
            "confidence": 0.95,
            "reason": "Corps polaire détecté avec morphologie compatible."
        }
    """

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "TitleCustom",
        parent=styles["Title"],
        fontSize=16,
        spaceAfter=10,
    )

    section_style = ParagraphStyle(
        "Section",
        parent=styles["Heading2"],
        spaceBefore=14,
        spaceAfter=6,
    )

    # Style dédié aux cellules de tableau contenant du texte potentiellement
    # long (ex. la justification de la classification) : permet le retour
    # à la ligne automatique dans la largeur de la colonne, contrairement
    # à une chaîne brute passée directement à Table().
    cell_style = ParagraphStyle(
        "TableCell",
        parent=styles["Normal"],
        fontSize=10,
        leading=13,
    )

    cell_style_bold = ParagraphStyle(
        "TableCellBold",
        parent=cell_style,
        fontName="Helvetica-Bold",
    )

    anomaly_style = ParagraphStyle(
        "Anomaly",
        parent=styles["Normal"],
        fontSize=9.5,
        leading=13,
        textColor=colors.HexColor("#B00020"),
    )

    doc = SimpleDocTemplate(
        output_path,
        pagesize=A4,
        topMargin=1.5 * cm,
        bottomMargin=1.5 * cm,
    )

    story = []

    # =========================================================
    # EN-TÊTE
    # =========================================================

    story.append(
        Paragraph(
            "RAPPORT D'ANALYSE AUTOMATIQUE — OVOCYTE",
            title_style,
        )
    )

    meta = (
        f"Date : {datetime.now().strftime('%d/%m/%Y')}"
        f"{'  |  Patient ID : ' + patient_id if patient_id else ''}"
        f"{'  |  Clinicien : ' + clinician_name if clinician_name else ''}"
    )

    story.append(
        Paragraph(
            meta,
            styles["Normal"],
        )
    )

    story.append(Spacer(1, 12))

    # =========================================================
    # IMAGE
    # =========================================================

    img_buffer = io.BytesIO(image_bytes)

    story.append(
        RLImage(
            img_buffer,
            width=9 * cm,
            height=9 * cm,
        )
    )

    story.append(Spacer(1, 10))

    # =========================================================
    # MESURES MORPHOMÉTRIQUES
    # =========================================================

    story.append(
        Paragraph(
            "Mesures morphométriques automatiques",
            section_style,
        )
    )

    def fmt(key_um, key_px, unit_um="µm"):
        """
        Affiche la mesure en µm si disponible.
        Sinon affiche la mesure en pixels.
        """

        value_um = measures.get(key_um)

        if value_um is not None:
            return f"{value_um:.1f} {unit_um}"

        value_px = measures.get(key_px)

        if value_px is not None:
            return f"{value_px:.1f} px (échelle non fournie)"

        return "Non disponible"

    rows = [
        ["Mesure", "Valeur"],
        [
            "Diamètre total ovocyte",
            fmt(
                "diameter_oocyte_um",
                "diameter_oocyte_px",
            ),
        ],
        [
            "Diamètre ooplasme",
            fmt(
                "diameter_ooplasme_um",
                "diameter_ooplasme_px",
            ),
        ],
        [
            "Épaisseur zona pellucida (ZP)",
            fmt(
                "zp_thickness_um",
                "zp_thickness_px",
            ),
        ],
        [
            "Largeur espace périvitellin (PVS)",
            fmt(
                "pvs_thickness_um",
                "pvs_thickness_px",
            ),
        ],
        [
            "Diamètre corps polaire (PBI)",
            fmt(
                "diameter_pbi_um",
                "diameter_pbi_px",
            ),
        ],
        [
            "Diamètre vésicule germinative (GV)",
            fmt(
                "diameter_gv_um",
                "diameter_gv_px",
            ),
        ],
    ]

    table = Table(
        rows,
        colWidths=[
            9 * cm,
            6 * cm,
        ],
    )

    table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#1155CC"),
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (-1, 0),
                    colors.white,
                ),
                (
                    "FONTSIZE",
                    (0, 0),
                    (-1, -1),
                    10,
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey,
                ),
                (
                    "ROWBACKGROUNDS",
                    (0, 1),
                    (-1, -1),
                    [
                        colors.white,
                        colors.HexColor("#F2F2F2"),
                    ],
                ),
            ]
        )
    )

    story.append(table)

    story.append(Spacer(1, 14))

    # =========================================================
    # SCORE DE QUALITÉ
    # =========================================================

    story.append(
        Paragraph(
            "Évaluation de qualité",
            section_style,
        )
    )

    if quality.get("score") is not None:

        score_txt = (
            f"Score de qualité : "
            f"<b>{quality['score']:.1f}/10</b><br/>"
            f"Statut : "
            f"<b>{quality['status']}</b><br/>"
            f"Recommandation : "
            f"{quality.get('recommendation', '')}"
        )

    else:

        score_txt = (
            "Score de qualité : "
            "non disponible<br/>"
            f"Statut : {quality.get('status', 'Non disponible')}"
        )

    story.append(
        Paragraph(
            score_txt,
            styles["Normal"],
        )
    )

    # --- Anomalies détectées : justifie le score critère par critère ---
    anomalies = quality.get("anomalies") or []

    if anomalies:

        story.append(Spacer(1, 8))

        story.append(
            Paragraph(
                "Anomalies détectées (justifiant le score ci-dessus) :",
                ParagraphStyle(
                    "AnomalyHeader",
                    parent=styles["Normal"],
                    fontSize=10,
                    fontName="Helvetica-Bold",
                ),
            )
        )

        story.append(
            ListFlowable(
                [
                    ListItem(Paragraph(a, anomaly_style), leftIndent=6)
                    for a in anomalies
                ],
                bulletType="bullet",
                start="•",
                leftIndent=14,
            )
        )

    story.append(Spacer(1, 14))

    # =========================================================
    # CLASSIFICATION
    # =========================================================

    story.append(
        Paragraph(
            "Classification automatique",
            section_style,
        )
    )

    # Valeurs par défaut si aucune classification n'est fournie
    if classification is None:
        classification = {
            "classification": "Indéterminé",
            "confidence": 0.0,
            "reason": "Classification non disponible.",
        }

    classification_name = classification.get(
        "classification",
        "Indéterminé",
    )

    confidence = classification.get(
        "confidence",
        0.0,
    )

    reason = classification.get(
        "reason",
        "Aucune justification disponible.",
    )

    # Le backend utilise actuellement une confiance entre 0 et 1.
    # Exemple : 0.50 -> 50 %
    confidence_percent = confidence * 100

    classification_rows = [
        [
            Paragraph("Classification", cell_style_bold),
            Paragraph(classification_name, cell_style),
        ],
        [
            Paragraph("Confiance", cell_style_bold),
            Paragraph(f"{confidence_percent:.1f} %", cell_style),
        ],
        [
            Paragraph("Justification", cell_style_bold),
            # Paragraph permet le retour à la ligne dans les 10 cm de
            # large de la colonne, au lieu de déborder/tronquer comme
            # une chaîne brute passée directement à Table().
            Paragraph(reason, cell_style),
        ],
    ]

    classification_table = Table(
        classification_rows,
        colWidths=[
            5 * cm,
            10 * cm,
        ],
    )

    classification_table.setStyle(
        TableStyle(
            [
                (
                    "BACKGROUND",
                    (0, 0),
                    (0, -1),
                    colors.HexColor("#1155CC"),
                ),
                (
                    "TEXTCOLOR",
                    (0, 0),
                    (0, -1),
                    colors.white,
                ),
                (
                    "FONTNAME",
                    (0, 0),
                    (0, -1),
                    "Helvetica-Bold",
                ),
                (
                    "FONTSIZE",
                    (0, 0),
                    (-1, -1),
                    10,
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.5,
                    colors.grey,
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP",
                ),
                (
                    "ROWBACKGROUNDS",
                    (1, 0),
                    (1, -1),
                    [
                        colors.white,
                        colors.HexColor("#F2F2F2"),
                    ],
                ),
            ]
        )
    )

    story.append(classification_table)

    story.append(Spacer(1, 14))

    # =========================================================
    # DISCLAIMER
    # =========================================================

    story.append(
        Paragraph(
            "<i>Analyse générée automatiquement par le système IA — "
            "décision finale à la charge de l'embryologiste.</i>",
            styles["Normal"],
        )
    )

    # =========================================================
    # GÉNÉRATION DU PDF
    # =========================================================

    doc.build(story)

    return output_path