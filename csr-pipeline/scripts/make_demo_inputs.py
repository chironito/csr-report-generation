"""Generate a small synthetic study package for the end-to-end demo.

Produces (in ./demo/):
  * StudyProtocol.docx      - TOC, sections, a table, a figure caption, references
  * StudySAP.docx           - statistical analysis plan
  * tables/Table 14.1.1.docx     - main table + two sub-tables
  * figures/Figure 15.1.1.docx    - one figure (tiny generated PNG)
  * listings/Listing 16.2.3.docx - a listing
  * template.docx           - report template with csr-instruction blocks
  * inputs.zip              - everything except the template, zipped

Requires python-docx (and Pillow-free: the PNG is written by hand).
"""
from __future__ import annotations

import os
import struct
import zipfile
import zlib

HERE = os.path.dirname(os.path.abspath(__file__))
DEMO = os.path.join(os.path.dirname(HERE), "demo")


# -- minimal PNG writer (no Pillow dependency) --------------------------------

def tiny_png(rgb=(60, 120, 180), width=120, height=80) -> bytes:
    def chunk(tag, data):
        c = tag + data
        return struct.pack(">I", len(data)) + c + struct.pack(">I", zlib.crc32(c))

    raw = b""
    for _ in range(height):
        raw += b"\x00" + bytes(rgb) * width
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr)
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def add_toc(doc):
    doc.add_paragraph("Table of Contents")
    for num, title, page in [
        ("1", "Introduction", "1"), ("2", "Study Objectives", "3"),
        ("3", "Study Design", "4"), ("4", "Study Population", "6"),
        ("5", "Study Treatments", "9"), ("6", "Statistical Methods", "12"),
        ("6.1", "Analysis Sets", "12"), ("6.2", "Primary Efficacy Analysis", "13"),
        ("6.3", "Safety Analyses", "15"), ("7", "Ethics", "18"),
    ]:
        doc.add_paragraph(f"{num} {title} {'.' * 20} {page}")


def make_protocol(path):
    from docx import Document

    doc = Document()
    doc.add_heading("Study Protocol XYZ-101", level=0)
    add_toc(doc)

    doc.add_heading("1 Introduction", level=1)
    doc.add_paragraph(
        "This protocol describes a randomized, double-blind, placebo-controlled "
        "study of XYZ-101 in adults with moderate asthma. The study evaluates "
        "the efficacy and safety of XYZ-101 5 mg administered once daily for "
        "24 weeks."
    )
    doc.add_heading("2 Study Objectives", level=1)
    doc.add_paragraph(
        "The primary objective is to evaluate whether XYZ-101 improves annualized "
        "asthma exacerbation rate compared with placebo over 24 weeks."
    )
    doc.add_heading("3 Study Design", level=1)
    doc.add_paragraph(
        "Approximately 480 participants will be randomized 1:1 to XYZ-101 or "
        "placebo. Randomization is stratified by baseline severity (moderate or "
        "severe). The study consists of a 2-week screening period, a 24-week "
        "treatment period, and a 4-week safety follow-up."
    )
    doc.add_heading("4 Study Population", level=1)
    doc.add_paragraph(
        "Key inclusion criteria: age 18 to 75 years, a documented diagnosis of "
        "asthma for at least 12 months, and at least two exacerbations in the "
        "prior year. Key exclusion criteria: current smoking or recent "
        "respiratory infection."
    )
    doc.add_paragraph("Table 4.1: Inclusion Criteria Summary")
    table = doc.add_table(rows=3, cols=2)
    table.style = "Table Grid"
    for i, (k, v) in enumerate([
        ("Criterion", "Requirement"),
        ("Age", "18 to 75 years"),
        ("Exacerbations", ">= 2 in prior 12 months"),
    ]):
        table.rows[i].cells[0].text = k
        table.rows[i].cells[1].text = v

    doc.add_heading("5 Study Treatments", level=1)
    doc.add_paragraph(
        "Study treatment is supplied as matching tablets. XYZ-101 5 mg or "
        "placebo is taken once daily in the morning with food."
    )
    doc.add_paragraph("Figure 5.1: Study Design Schematic")
    doc.add_paragraph(
        "The schematic shows screening, treatment, and follow-up periods. "
        "(Figure image not embedded in the demo protocol.)"
    )

    doc.add_heading("6 Statistical Methods", level=1)
    doc.add_heading("6.1 Analysis Sets", level=2)
    doc.add_paragraph(
        "The Full Analysis Set includes all randomized participants. The "
        "Per-Protocol Set excludes participants with major protocol deviations. "
        "The Safety Analysis Set includes all participants receiving at least "
        "one dose of study treatment."
    )
    doc.add_heading("6.2 Primary Efficacy Analysis", level=2)
    doc.add_paragraph(
        "The primary endpoint is the annualized asthma exacerbation rate over "
        "24 weeks. The rate ratio of XYZ-101 versus placebo is estimated with "
        "a negative binomial model including log of exposure time as an offset "
        "and baseline severity as a covariate. The primary comparison is "
        "two-sided at alpha 0.05."
    )
    doc.add_heading("6.3 Safety Analyses", level=2)
    doc.add_paragraph(
        "Safety is assessed through adverse events, vital signs, laboratory "
        "parameters, and ECG. Descriptive statistics are provided by treatment "
        "group; no formal hypothesis testing is performed for safety endpoints."
    )
    doc.add_heading("7 Ethics", level=1)
    doc.add_paragraph(
        "The study is conducted in accordance with the Declaration of Helsinki, "
        "ICH GCP, and applicable regulatory requirements."
    )
    doc.add_heading("8 References", level=1)
    for i, ref in enumerate([
        "Global Initiative for Asthma. Global Strategy for Asthma Management "
        "and Prevention (2024 update).",
        "ICH E9 Statistical Principles for Clinical Trials.",
    ], start=1):
        doc.add_paragraph(f"[{i}] {ref}")
    doc.save(path)


def make_sap(path):
    from docx import Document

    doc = Document()
    doc.add_heading("Statistical Analysis Plan XYZ-101", level=0)
    add_toc(doc)
    doc.add_heading("1 General", level=1)
    doc.add_paragraph(
        "This SAP describes the planned analyses for study XYZ-101 and is "
        "based on Protocol version 2.0."
    )
    doc.add_heading("2 Analysis Populations", level=1)
    doc.add_paragraph(
        "Analysis populations are the Full Analysis Set (FAS), the "
        "Per-Protocol Set (PPS), and the Safety Analysis Set (SAS), as "
        "defined in Protocol section 6.1."
    )
    doc.add_heading("3 Primary Endpoint Analysis", level=1)
    doc.add_paragraph(
        "The primary endpoint is the annualized exacerbation rate. The "
        "negative binomial model includes treatment group, baseline severity "
        "stratum, and region as covariates. Missing data are handled via "
        "treatment-policy imputation."
    )
    doc.add_heading("4 Safety Analyses", level=1)
    doc.add_paragraph(
        "Adverse events are coded with MedDRA 27.0. Exposure-adjusted incidence "
        "rates are summarized for selected events of special interest."
    )
    doc.save(path)


def make_tables(path):
    from docx import Document

    doc = Document()
    doc.add_heading("Table 14.1.1: Summary of Primary Efficacy", level=1)
    doc.add_paragraph("Table 14.1.1: Primary Efficacy Results - Overall Population")

    def add(rows):
        table = doc.add_table(rows=len(rows), cols=len(rows[0]))
        table.style = "Table Grid"
        for i, row in enumerate(rows):
            for j, value in enumerate(row):
                table.rows[i].cells[j].text = value

    add([["Treatment", "N", "Exacerbation Rate", "Rate Ratio (95% CI)", "p-value"],
         ["XYZ-101 5 mg", "240", "0.42", "-", "-"],
         ["Placebo", "238", "0.87", "-", "-"],
         ["Rate ratio (95% CI)", "-", "-", "0.48 (0.36, 0.65)", "<0.001"]])

    doc.add_paragraph("Table 14.1.1.1: Primary Efficacy Results - Moderate Severity")
    add([["Treatment", "N", "Rate Ratio (95% CI)"],
         ["XYZ-101 5 mg", "120", "0.51 (0.34, 0.77)"],
         ["Placebo", "118", "-"]])

    doc.add_paragraph("Table 14.1.1.2: Primary Efficacy Results - Severe Severity")
    add([["Treatment", "N", "Rate Ratio (95% CI)"],
         ["XYZ-101 5 mg", "120", "0.45 (0.29, 0.70)"],
         ["Placebo", "120", "-"]])
    doc.save(path)


def make_listing(path):
    from docx import Document

    doc = Document()
    doc.add_heading("Listing 16.2.3: Participants With Serious Adverse Events", level=1)
    doc.add_paragraph("Listing 16.2.3: Serious Adverse Events by Participant")
    table = doc.add_table(rows=3, cols=4)
    table.style = "Table Grid"
    for i, row in enumerate([
        ["Participant", "Treatment", "Event", "Outcome"],
        ["0102", "Placebo", "Asthma exacerbation", "Recovered"],
        ["0207", "XYZ-101", "Pneumonia", "Recovered"],
    ]):
        for j, value in enumerate(row):
            table.rows[i].cells[j].text = value
    doc.save(path)


def make_figures(path, png_path):
    from docx import Document

    doc = Document()
    doc.add_heading("Figure 15.1.1: Primary Efficacy Forest Plot", level=1)
    doc.add_paragraph("Figure 15.1.1: Forest Plot of Annualized Exacerbation Rate Ratio")
    doc.add_picture(png_path, width=3168000)  # 3.5 inches in EMU
    doc.save(path)


def make_template(path):
    from docx import Document

    doc = Document()
    doc.add_heading("Clinical Study Report XYZ-101", level=0)
    doc.add_heading("1 Introduction", level=1)
    doc.add_paragraph("{{#csr-instruction")
    doc.add_paragraph("id: intro-overview")
    doc.add_paragraph("refs:")
    doc.add_paragraph("  - 1 Introduction")
    doc.add_paragraph("  - 3 Study Design")
    doc.add_paragraph("instruction: |")
    doc.add_paragraph(
        "Write an overview of the study: design, treatment, duration and "
        "objectives, grounded in the Protocol introduction and study design."
    )
    doc.add_paragraph("#}}")

    doc.add_heading("2 Statistical Methods", level=1)
    doc.add_paragraph("{{#csr-instruction")
    doc.add_paragraph("id: stats-methods")
    doc.add_paragraph("refs:")
    doc.add_paragraph("  - 6.1 Analysis Sets")
    doc.add_paragraph("  - 6.2 Primary Efficacy Analysis")
    doc.add_paragraph("instruction: |")
    doc.add_paragraph(
        "Describe the analysis sets and the primary efficacy analysis method "
        "as specified in the Protocol and SAP."
    )
    doc.add_paragraph("#}}")

    doc.add_heading("3 Results", level=1)
    doc.add_paragraph("{{#csr-instruction")
    doc.add_paragraph("id: results-primary")
    doc.add_paragraph("refs:")
    doc.add_paragraph("  - 6.2 Primary Efficacy Analysis")
    doc.add_paragraph("tfls:")
    doc.add_paragraph('  - number: "14.1.1"')
    doc.add_paragraph('    subtables: 14.1.1.1, 14.1.1.2')
    doc.add_paragraph("instruction: |")
    doc.add_paragraph(
        "Summarise the primary efficacy results and insert the main efficacy "
        "table with its severity sub-tables."
    )
    doc.add_paragraph("#}}")

    doc.add_heading("4 Figures", level=1)
    doc.add_paragraph("{{#csr-instruction")
    doc.add_paragraph("id: figures-insert")
    doc.add_paragraph('figures:')
    doc.add_paragraph('  - "15.1.1"')
    doc.add_paragraph("instruction: |")
    doc.add_paragraph(
        "Insert the primary efficacy forest plot figure. No narrative needed."
    )
    doc.add_paragraph("#}}")

    doc.add_heading("5 Listings", level=1)
    doc.add_paragraph("{{#csr-instruction")
    doc.add_paragraph("id: listing-insert")
    doc.add_paragraph('tfls:')
    doc.add_paragraph('  - title: Serious Adverse Events by Participant')
    doc.add_paragraph("instruction: |")
    doc.add_paragraph("Insert the serious adverse events listing.")
    doc.add_paragraph("#}}")
    doc.save(path)


def main():
    os.makedirs(os.path.join(DEMO, "tables"), exist_ok=True)
    os.makedirs(os.path.join(DEMO, "figures"), exist_ok=True)
    os.makedirs(os.path.join(DEMO, "listings"), exist_ok=True)

    png = os.path.join(DEMO, "figures", "forest.png")
    with open(png, "wb") as fh:
        fh.write(tiny_png())

    make_protocol(os.path.join(DEMO, "StudyProtocol.docx"))
    make_sap(os.path.join(DEMO, "StudySAP.docx"))
    make_tables(os.path.join(DEMO, "tables", "Table_14.1.1.docx"))
    make_listing(os.path.join(DEMO, "listings", "Listing_16.2.3.docx"))
    make_figures(os.path.join(DEMO, "figures", "Figure_15.1.1.docx"), png)
    make_template(os.path.join(DEMO, "template.docx"))

    zip_path = os.path.join(DEMO, "inputs.zip")
    with zipfile.ZipFile(zip_path, "w") as zf:
        for folder, name in [
            ("", "StudyProtocol.docx"), ("", "StudySAP.docx"),
            ("tables", "Table_14.1.1.docx"),
            ("figures", "Figure_15.1.1.docx"),
            ("listings", "Listing_16.2.3.docx"),
        ]:
            zf.write(os.path.join(DEMO, folder, name),
                     arcname=f"study/{folder}/{name}".replace("//", "/"))
    print(f"demo inputs written to {DEMO}")


if __name__ == "__main__":
    main()
