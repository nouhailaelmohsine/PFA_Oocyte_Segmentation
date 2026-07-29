"""
report_generator.py
=========================================================
Génère un rapport PDF d'analyse d'ovocyte à partir des mesures
morphométriques et du score de qualité déjà calculés.
"""

import io
from datetime import datetime

from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image as RLImage,
)
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle


def generate_pdf_report(
    output_path,
    image_bytes,          # bytes PNG de l'image (ou overlay) à inclure
    measures: dict,
    quality: dict,
    class_stats: dict,
    patient_id: str = None,
    clinician_name: str = None,
):
    """
    Crée le rapport PDF et l'écrit dans output_path.

    Parameters
    ----------
    image_bytes : bytes
        Image (overlay masque/original) au format PNG, en mémoire.
    measures : dict
        Sortie de morphometry.compute_morphometry().
    quality : dict
        Sortie de quality_score.compute_quality_score().
    class_stats : dict
        Sortie de morphometry.class_percentages().
    """

    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], fontSize=16, spaceAfter=10
    )
    section_style = ParagraphStyle(
        "Section", parent=styles["Heading2"], spaceBefore=14, spaceAfter=6
    )

    doc = SimpleDocTemplate(output_path, pagesize=A4,
                             topMargin=1.5 * cm, bottomMargin=1.5 * cm)
    story = []

    # ---- En-tête ----
    story.append(Paragraph("RAPPORT D'ANALYSE AUTOMATIQUE — OVOCYTE", title_style))
    meta = (
        f"Date : {datetime.now().strftime('%d/%m/%Y')}"
        f"{'  |  Patient ID : ' + patient_id if patient_id else ''}"
        f"{'  |  Clinicien : ' + clinician_name if clinician_name else ''}"
    )
    story.append(Paragraph(meta, styles["Normal"]))
    story.append(Spacer(1, 12))

    # ---- Image ----
    img_buffer = io.BytesIO(image_bytes)
    story.append(RLImage(img_buffer, width=9 * cm, height=9 * cm))
    story.append(Spacer(1, 10))

    # ---- Mesures morphométriques ----
    story.append(Paragraph("Mesures morphométriques automatiques", section_style))

    def fmt(key_um, key_px, unit_um="µm"):
        v = measures.get(key_um)
        if v is not None:
            return f"{v:.1f} {unit_um}"
        return f"{measures.get(key_px, 0):.1f} px (échelle non fournie)"

    rows = [
        ["Mesure", "Valeur"],
        ["Diamètre total ovocyte", fmt("diameter_oocyte_um", "diameter_oocyte_px")],
        ["Diamètre ooplasme", fmt("diameter_ooplasme_um", "diameter_ooplasme_px")],
        ["Épaisseur zona pellucida (ZP)", fmt("zp_thickness_um", "zp_thickness_px")],
        ["Largeur espace périvitellin (PVS)", fmt("pvs_thickness_um", "pvs_thickness_px")],
        ["Diamètre corps polaire (PBI)", fmt("diameter_pbi_um", "diameter_pbi_px")],
    ]

    table = Table(rows, colWidths=[9 * cm, 6 * cm])
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1155CC")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F2F2F2")]),
    ]))
    story.append(table)
    story.append(Spacer(1, 14))

    # ---- Score de qualité ----
    story.append(Paragraph("Évaluation de qualité", section_style))
    score_txt = (
        f"Score de qualité : <b>{quality['score']}/10</b><br/>"
        f"Statut : <b>{quality['status']}</b><br/>"
        f"Recommandation : {quality['recommendation']}"
        if quality.get("score") is not None else
        f"Score de qualité : non disponible<br/>Statut : {quality['status']}"
    )
    story.append(Paragraph(score_txt, styles["Normal"]))
    story.append(Spacer(1, 14))

    # ---- Pied de page / disclaimer ----
    story.append(Paragraph(
        "<i>Analyse générée automatiquement par le système IA — "
        "décision finale à la charge de l'embryologiste.</i>",
        styles["Normal"],
    ))

    doc.build(story)
    return output_path