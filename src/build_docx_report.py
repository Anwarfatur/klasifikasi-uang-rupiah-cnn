import json
from pathlib import Path

import docx
import pandas as pd
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor

from src.config import PROJECT_ROOT, RESULTS_DIR, WORKSPACE_ROOT

TEMPLATE_PATH = WORKSPACE_ROOT / "TEMPLATEPENULISAN" / "Template Laporan Project PCD.docx"
OUTPUT_PATH = PROJECT_ROOT / "documentation" / "Laporan_Akhir_PCD.docx"

FONT_NAME = "Cambria"
BLACK = RGBColor(0x00, 0x00, 0x00)
MUTED = RGBColor(0x33, 0x33, 0x33)


def enable_update_fields_on_open(doc: docx.Document):
    settings = doc.settings.element
    if settings.find(qn("w:updateFields")) is None:
        el = OxmlElement("w:updateFields")
        el.set(qn("w:val"), "true")
        settings.append(el)


def set_run_font(run, size_pt: float = 12.0, bold: bool = False, italic: bool = False, color: RGBColor = BLACK):
    run.font.name = FONT_NAME
    run.font.size = Pt(size_pt)
    run.bold = bold
    run.italic = italic
    run.font.color.rgb = color
    rPr = run._r.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.insert(0, rFonts)
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        rFonts.set(qn(f"w:{attr}"), FONT_NAME)


def clear_body_after(doc: docx.Document, keep_up_to_text: str):
    body = doc.element.body
    children = list(body)
    cut_idx = None
    for idx, el in enumerate(children):
        if el.tag.endswith("}p"):
            txt = "".join(t.text for t in el.findall(".//" + qn("w:t")) if t.text).strip()
            if keep_up_to_text in txt:
                cut_idx = idx
                break
    if cut_idx is None:
        raise RuntimeError(f"Anchor paragraph not found in template: {keep_up_to_text}")

    # Remove all body elements from cut_idx onward except final sectPr.
    for el in children[cut_idx:]:
        if not el.tag.endswith("}sectPr"):
            body.remove(el)


def replace_sdt_with_list(doc: docx.Document, sdt_index: int, entries: list[str], note: str):
    body = doc.element.body
    sdts = [el for el in body if el.tag.endswith("}sdt")]
    if sdt_index >= len(sdts):
        return
    sdt = sdts[sdt_index]
    parent = sdt.getparent()
    pos = list(parent).index(sdt)
    parent.remove(sdt)

    for offset, line in enumerate(entries):
        p = OxmlElement("w:p")
        pPr = OxmlElement("w:pPr")
        spacing = OxmlElement("w:spacing")
        spacing.set(qn("w:after"), "60")
        spacing.set(qn("w:line"), "276")
        spacing.set(qn("w:lineRule"), "auto")
        pPr.append(spacing)
        p.append(pPr)

        r = OxmlElement("w:r")
        rPr = OxmlElement("w:rPr")
        rFonts = OxmlElement("w:rFonts")
        for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
            rFonts.set(qn(f"w:{attr}"), FONT_NAME)
        rPr.append(rFonts)
        sz = OxmlElement("w:sz")
        sz.set(qn("w:val"), "22")
        rPr.append(sz)
        r.append(rPr)
        t = OxmlElement("w:t")
        t.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
        t.text = line
        r.append(t)
        p.append(r)
        parent.insert(pos + offset, p)

    # Small italic helper note for updating dynamic page numbers if desired.
    p_note = OxmlElement("w:p")
    pPr = OxmlElement("w:pPr")
    sp = OxmlElement("w:spacing")
    sp.set(qn("w:before"), "80")
    sp.set(qn("w:after"), "120")
    pPr.append(sp)
    p_note.append(pPr)
    r = OxmlElement("w:r")
    rPr = OxmlElement("w:rPr")
    rFonts = OxmlElement("w:rFonts")
    for attr in ("ascii", "hAnsi", "cs", "eastAsia"):
        rFonts.set(qn(f"w:{attr}"), FONT_NAME)
    rPr.append(rFonts)
    rPr.append(OxmlElement("w:i"))
    sz = OxmlElement("w:sz")
    sz.set(qn("w:val"), "18")
    rPr.append(sz)
    col = OxmlElement("w:color")
    col.set(qn("w:val"), "555555")
    rPr.append(col)
    r.append(rPr)
    t = OxmlElement("w:t")
    t.text = note
    r.append(t)
    p_note.append(r)
    parent.insert(pos + len(entries), p_note)


def add_chapter_heading(doc: docx.Document, number_roman: str, title: str, page_break_before: bool = False):
    p = doc.add_paragraph()
    p.paragraph_format.page_break_before = page_break_before
    p.paragraph_format.space_before = Pt(12 if not page_break_before else 0)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.keep_with_next = True
    # Set outlineLvl=0 so Word recognizes chapters in Navigation Pane and automatic TOC.
    pPr = p._p.get_or_add_pPr()
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), "0")
    pPr.append(outline)

    r = p.add_run(f"{number_roman}. {title}")
    set_run_font(r, size_pt=12.0, bold=True)
    return p


def add_subheading(doc: docx.Document, code: str, title: str):
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = True
    pPr = p._p.get_or_add_pPr()
    outline = OxmlElement("w:outlineLvl")
    outline.set(qn("w:val"), "1")
    pPr.append(outline)

    r = p.add_run(f"{code} {title}")
    set_run_font(r, size_pt=12.0, bold=True)
    return p


def add_body_p(doc: docx.Document, text: str, bold_prefix: str | None = None, space_after: float = 6.0):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.line_spacing = 1.5
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        set_run_font(r0, size_pt=12.0, bold=True)
    r1 = p.add_run(text)
    set_run_font(r1, size_pt=12.0, bold=False)
    return p


def add_bullet(doc: docx.Document, text: str, bold_prefix: str | None = None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.35)
    p.paragraph_format.first_line_indent = Inches(-0.18)
    p.paragraph_format.line_spacing = 1.35
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(4)

    rb = p.add_run("- ")
    set_run_font(rb, size_pt=12.0, bold=True)
    if bold_prefix:
        r0 = p.add_run(bold_prefix)
        set_run_font(r0, size_pt=12.0, bold=True)
    r1 = p.add_run(text)
    set_run_font(r1, size_pt=12.0, bold=False)
    return p


def add_caption(doc: docx.Document, label: str, keep_with_next: bool = False):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(6 if keep_with_next else 4)
    p.paragraph_format.space_after = Pt(4 if keep_with_next else 10)
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.keep_with_next = keep_with_next
    r = p.add_run(label)
    set_run_font(r, size_pt=10.5, bold=False, italic=True, color=MUTED)
    return p


def add_figure(doc: docx.Document, image_path: Path, caption: str, width_in: float = 5.8):
    if not image_path.exists():
        raise FileNotFoundError(f"Required figure missing: {image_path}")
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(image_path), width=Inches(width_in))
    add_caption(doc, caption, keep_with_next=False)


def style_cell(cell, text: str, bold: bool = False, align=WD_ALIGN_PARAGRAPH.LEFT, bg_hex: str | None = None, size_pt: float = 9.5):
    cell.text = ""
    cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
    p = cell.paragraphs[0]
    p.alignment = align
    p.paragraph_format.space_before = Pt(2)
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.1
    r = p.add_run(str(text))
    set_run_font(r, size_pt=size_pt, bold=bold)
    if bg_hex:
        tcPr = cell._tc.get_or_add_tcPr()
        shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{bg_hex}"/>')
        tcPr.append(shd)


def add_styled_table(doc: docx.Document, caption: str, headers: list[str], rows: list[list[str]], col_alignments=None, font_pt: float = 9.5):
    add_caption(doc, caption, keep_with_next=True)
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    # Apply crisp academic borders.
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="444444"/>'
        '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="444444"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="BBBBBB"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    tblPr.append(borders)

    # Header row
    hdr_row = table.rows[0]
    trPr = hdr_row._tr.get_or_add_trPr()
    trPr.append(OxmlElement("w:tblHeader"))
    trPr.append(OxmlElement("w:cantSplit"))
    for j, h_text in enumerate(headers):
        al = col_alignments[j] if col_alignments else WD_ALIGN_PARAGRAPH.LEFT
        style_cell(hdr_row.cells[j], h_text, bold=True, align=al, bg_hex="E6ECEF", size_pt=font_pt)

    for i, row_vals in enumerate(rows):
        row = table.rows[i + 1]
        r_trPr = row._tr.get_or_add_trPr()
        r_trPr.append(OxmlElement("w:cantSplit"))
        bg = "F8FAFB" if i % 2 == 1 else None
        is_bold_row = str(row_vals[0]).startswith("Total") or str(row_vals[0]) == "MobileNetV2 (RGB)"
        for j, val in enumerate(row_vals):
            al = col_alignments[j] if col_alignments else WD_ALIGN_PARAGRAPH.LEFT
            style_cell(row.cells[j], val, bold=is_bold_row, align=al, bg_hex=bg, size_pt=font_pt)

    p_sp = doc.add_paragraph()
    p_sp.paragraph_format.space_before = Pt(0)
    p_sp.paragraph_format.space_after = Pt(6)
    return table


def build_report():
    with (RESULTS_DIR / "audit_summary.json").open("r", encoding="utf-8") as f:
        audit = json.load(f)
    with (RESULTS_DIR / "split_summary.json").open("r", encoding="utf-8") as f:
        splits = json.load(f)
    summary_df = pd.read_csv(RESULTS_DIR / "experiment_summary.csv")

    doc = docx.Document(str(TEMPLATE_PATH))
    enable_update_fields_on_open(doc)

    # 1. Update cover title & year while preserving original logo, spacing, and empty member placeholders.
    for p in doc.paragraphs[:35]:
        txt = p.text.strip()
        if txt == "JUDUL PROJECT":
            p.text = ""
            r = p.add_run("KLASIFIKASI KEASLIAN UANG RUPIAH MENGGUNAKAN\nCONVOLUTIONAL NEURAL NETWORK (CNN)")
            set_run_font(r, size_pt=14.0, bold=True)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        elif txt == "2023":
            for r in p.runs:
                if "2023" in r.text:
                    r.text = r.text.replace("2023", "2026")

    # Keep cover table member names empty / placeholder as requested.
    if doc.tables:
        cover_tbl = doc.tables[0]
        placeholders = [
            ["[Nama Mahasiswa 1]", "[NIM]", "Ketua", "[Pagi / Malam A/B]"],
            ["[Nama Mahasiswa 2]", "[NIM]", "Anggota", "[Pagi / Malam A/B]"],
            ["[Nama Mahasiswa 3]", "[NIM]", "Anggota", "[Pagi / Malam A/B]"],
        ]
        for r_idx, row_vals in enumerate(placeholders):
            if r_idx < len(cover_tbl.rows):
                for c_idx, val in enumerate(row_vals):
                    if c_idx < len(cover_tbl.rows[r_idx].cells):
                        cell = cover_tbl.rows[r_idx].cells[c_idx]
                        cell.text = val
                        for p in cell.paragraphs:
                            for r in p.runs:
                                set_run_font(r, size_pt=11.0, bold=False)

    # 2. Replace stale Google-Docs SDTs in Daftar Isi, Daftar Tabel, and Daftar Gambar with real entries.
    replace_sdt_with_list(
        doc,
        0,
        [
            "DAFTAR ISI",
            "DAFTAR TABEL",
            "DAFTAR GAMBAR",
            "I. Business Understanding",
            "II. Data Understanding",
            "III. Data Preparation",
            "IV. Modeling",
            "V. Evaluation",
            "VI. Deployment",
            "DAFTAR PUSTAKA",
        ],
        "Catatan: untuk menampilkan nomor halaman otomatis di Microsoft Word, buka tab References > Table of Contents (atau perbarui field).",
    )
    replace_sdt_with_list(
        doc,
        0,
        [
            "Tabel 1. Rencana Pengerjaan Project Berdasarkan Enam Tahapan CRISP-DM",
            "Tabel 2. Deskripsi dan Hasil Audit Duplikasi Dataset Money2 Berdasarkan Hash MD5",
            "Tabel 3. Pembagian Dataset Group-Aware (Holdout Split dan 4-Fold Group CV)",
            "Tabel 4. Konfigurasi Arsitektur dan Hyperparameter Empat Eksperimen CNN",
            "Tabel 5. Hasil Evaluasi Empat Konfigurasi Model pada Holdout Test (n = 35)",
            "Tabel 6. Hasil Evaluasi Gabungan 4-Fold Group Cross-Validation (n = 200)",
        ],
        "Daftar tabel sesuai urutan kemunculan pada Bab I sampai Bab V.",
    )
    replace_sdt_with_list(
        doc,
        0,
        [
            "Gambar 1. Audit Duplikasi Dataset Money2 Berdasarkan Hash MD5 (360 -> 200 Citra Unik)",
            "Gambar 2. Sampel Citra Area Watermark Dataset Money2 Setelah Deduplikasi",
            "Gambar 3. Distribusi Pembagian Dataset Group-Aware (Train, Validation, Test)",
            "Gambar 4. Perbandingan Citra RGB Asli vs Preprocessing CLAHE (LAB Color Space)",
            "Gambar 5. Grafik Training dan Validation Accuracy serta Loss (Group-Aware Holdout)",
            "Gambar 6. Confusion Matrix Empat Konfigurasi Model pada Holdout Test (n = 35)",
            "Gambar 7. Confusion Matrix Gabungan 4-Fold Group Cross-Validation (n = 200)",
            "Gambar 8. Perbandingan Performa Empat Konfigurasi Model pada 4-Fold Group CV (n = 200)",
            "Gambar 9. Visualisasi Area Fokus Model (Grad-CAM) pada Sampel Holdout Test",
        ],
        "Daftar gambar sesuai urutan kemunculan pada Bab II sampai Bab V.",
    )

    # 3. Clear template instruction body starting from "Business Undestanding".
    clear_body_after(doc, "Business Undestanding")

    # =========================================================================
    # BAB I. BUSINESS UNDERSTANDING
    # =========================================================================
    add_chapter_heading(doc, "I", "Business Understanding", page_break_before=False)

    add_subheading(doc, "1.1", "Latar Belakang Masalah")
    add_body_p(
        doc,
        "Peredaran uang kertas Rupiah palsu menimbulkan kerugian finansial secara langsung bagi masyarakat maupun "
        "pelaku usaha yang menerima pembayaran tunai. Pemeriksaan keaslian uang secara konvensional menggunakan metode "
        "3D (Dilihat, Diraba, Diterawang) sangat bergantung pada ketelitian visual masing-masing individu dan kondisi "
        "pencahayaan sekitar. Salah satu ciri keamanan utama pada uang kertas Rupiah yang diamati saat diterawang "
        "adalah tanda air (watermark) berupa bayangan potret pahlawan serta angka pecahan (electrotype).",
    )
    add_body_p(
        doc,
        "Pada penelitian referensi oleh Harsani, Muhammad, dan Negara (Jurnal Sains dan Teknologi, Vol. 13 No. 2, "
        "2024, hal. 328-337), identifikasi keaslian uang menggunakan Convolutional Neural Network (CNN) dilakukan pada "
        "citra uang utuh dengan kelas uang palsu yang dibuat melalui penyuntingan Photoshop. Model modifikasi terbaik "
        "pada penelitian tersebut mencapai akurasi pelatihan 97,8% namun akurasi validasi 82,65% dengan validation "
        "loss 69,9%, yang mengindikasikan terjadinya overfitting.",
    )
    add_body_p(
        doc,
        "Sebagai pengembangan dari penelitian referensi, project akhir ini membangun aplikasi Computer Vision "
        "berbasis PyTorch dan Streamlit untuk mengklasifikasikan citra close-up area tanda air (watermark) uang "
        "kertas Rupiah pecahan Rp 50.000 dan Rp 100.000 saat diterawang ke dalam dua kategori, yaitu Asli dan Palsu. "
        "Pengembangan mencakup audit duplikasi dataset berbasis hash MD5, pembagian data Group-Aware untuk mencegah "
        "kebocoran antar-lembar uang, evaluasi empiris preprocessing CLAHE pada ruang warna LAB, perbandingan Custom "
        "CNN dengan Transfer Learning MobileNetV2, serta visualisasi Grad-CAM.",
    )

    add_subheading(doc, "1.2", "Identifikasi Masalah dan Tujuan")
    add_bullet(
        doc,
        "Membangun aplikasi Computer Vision berbasis web (Streamlit) yang menerima gambar area watermark uang kertas "
        "Rupiah pecahan Rp 50.000 dan Rp 100.000, memprosesnya, lalu menampilkan hasil klasifikasi (Asli atau Palsu) "
        "beserta confidence score dalam persentase.",
    )
    add_bullet(
        doc,
        "Mengaudit kebersihan dataset publik Money2 untuk mendeteksi duplikat identik dan salah ketik penamaan grup, "
        "kemudian membagi data secara Group-Aware agar tidak terjadi data leakage antar-lembar uang.",
    )
    add_bullet(
        doc,
        "Mengevaluasi secara objektif pengaruh teknik Pengolahan Citra Digital CLAHE (LAB color space) serta "
        "membandingkan kinerja arsitektur Custom CNN (dibangun dari awal) dan Transfer Learning MobileNetV2.",
    )
    add_bullet(
        doc,
        "Menyediakan visualisasi Grad-CAM pada aplikasi agar pengguna dapat memeriksa area citra yang mempengaruhi "
        "keputusan model, sekaligus menjelaskan keterbatasan model secara akademis.",
    )

    add_subheading(doc, "1.3", "Solusi yang Ditawarkan")
    add_body_p(
        doc,
        "Solusi yang dibangun berupa pipeline Pengolahan Citra Digital dan Deep Learning yang terstruktur menggunakan "
        "Python 3.13 dan PyTorch murni. Pipeline dimulai dari audit MD5 non-destruktif, normalisasi grup lembar uang, "
        "preprocessing (resize 224 x 224 piksel, normalisasi kanal RGB, augmentasi khusus data latih, serta variasi "
        "CLAHE pada kanal luminance LAB), pelatihan 4 konfigurasi model dengan WeightedRandomSampler dan pemilihan "
        "checkpoint berbasis Macro F1-Score, evaluasi menggunakan Holdout Test dan 4-Fold Group Cross-Validation, "
        "hingga deployment aplikasi web lokal berbasis Streamlit.",
    )

    add_subheading(doc, "1.4", "Pengguna, Business Objectives, Assess Situation, dan Project Plan")
    add_bullet(
        doc,
        "Mahasiswa dan dosen mata kuliah Pengolahan Citra Digital sebagai studi kasus terapan audit data, "
        "preprocessing kontras lokal (CLAHE), transfer learning, dan interpretabilitas CNN (Grad-CAM).",
        bold_prefix="Pengguna akademis: ",
    )
    add_bullet(
        doc,
        "Pelaku usaha kecil atau masyarakat umum (dalam konteks edukasi dan purwarupa eksperimen) sebagai alat bantu "
        "penyaringan awal citra tanda air uang pecahan Rp 50.000 dan Rp 100.000 saat diterawang.",
        bold_prefix="Pengguna umum (purwarupa): ",
    )
    add_bullet(
        doc,
        "Komputasi lokal menggunakan PC Windows dengan Python 3.13.0 berbasis CPU (tanpa GPU CUDA), sehingga dipilih "
        "arsitektur ringan (Custom CNN 4 blok dan MobileNetV2) agar proses training dan inferensi berjalan cepat.",
        bold_prefix="Assess Situation: ",
    )
    add_bullet(
        doc,
        "Menghasilkan model klasifikasi biner yang seimbang dengan memantau Accuracy, Precision, Recall, Macro "
        "F1-Score, F1 kelas Palsu, dan ROC-AUC pada pengujian bebas kebocoran lembar uang.",
        bold_prefix="Data Mining Goals: ",
    )

    add_styled_table(
        doc,
        "Tabel 1. Rencana Pengerjaan Project Berdasarkan Enam Tahapan CRISP-DM",
        ["Tahap", "Fase CRISP-DM", "Aktivitas Utama", "Luaran Terverifikasi"],
        [
            ["1", "Business Understanding", "Analisis ketentuan tugas, kajian jurnal referensi, perumusan ruang lingkup", "Rancangan sistem dan arsitektur"],
            ["2", "Data Understanding", "Audit 360 file Money2 (hash MD5, resolusi, kanal, inspeksi visual)", "audit_summary.json dan grafik EDA"],
            ["3", "Data Preparation", "Deduplikasi 160 file, normalisasi typo grup, Group-Aware split, CLAHE", "200 citra unik dan dataset_splits.csv"],
            ["4", "Modeling", "Pelatihan Custom CNN & MobileNetV2 (RGB dan CLAHE) + 4-Fold Group CV", "4 model terlatih dan best_model.pt"],
            ["5", "Evaluation", "Pengukuran metrik, Confusion Matrix, kurva loss/acc, Grad-CAM, audit final", "experiment_summary.csv dan grafik evaluasi"],
            ["6", "Deployment", "Pengembangan aplikasi web Streamlit lokal, uji fungsi inti & dokumentasi", "streamlit_app.py, README, dan laporan"],
        ],
        col_alignments=[WD_ALIGN_PARAGRAPH.CENTER, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT, WD_ALIGN_PARAGRAPH.LEFT],
        font_pt=9.5,
    )

    # =========================================================================
    # BAB II. DATA UNDERSTANDING
    # =========================================================================
    add_chapter_heading(doc, "II", "Data Understanding", page_break_before=True)

    add_subheading(doc, "2.1", "Sumber Data dan Referensi Kode")
    add_bullet(
        doc,
        "Dataset publik Money2 dari Kaggle (https://www.kaggle.com/datasets/hashimatulzaria/money2), disimpan lokal "
        "pada folder DATASET/archive/MONEY/. Catatan: tangkapan layar halaman Kaggle Money2 dapat ditambahkan langsung "
        "pada bagian ini apabila diperlukan untuk kelengkapan lampiran cetak.",
        bold_prefix="Sumber Dataset: ",
    )
    add_bullet(
        doc,
        "Harsani, P., Muhammad, M., & Negara, T. P. (2024). Identifikasi Citra untuk Membedakan Uang Asli dan Palsu "
        "Menggunakan Algoritma Convolutional Neural Network (CNN). Jurnal Sains dan Teknologi, 13(2), 328-337 "
        "(https://doi.org/10.23887/jstundiksha.v13i2.83416).",
        bold_prefix="Jurnal Referensi: ",
    )
    add_bullet(
        doc,
        "Seluruh source code pipeline (folder PCD_PROJECT/src/) dan aplikasi web (PCD_PROJECT/app/streamlit_app.py) "
        "dikembangkan secara mandiri menggunakan Python 3.13, PyTorch, Torchvision, OpenCV, Scikit-learn, Matplotlib, "
        "dan Streamlit.",
        bold_prefix="Sumber Kode: ",
    )

    add_subheading(doc, "2.2", "Deskripsi Data")
    res_min = audit["resolution_min"]
    res_max = audit["resolution_max"]
    res_med = audit["resolution_median"]
    add_body_p(
        doc,
        f"Dataset mentah Money2 terdiri atas {audit['raw_total']} file citra berformat JPEG (.jpg) dengan 3 kanal "
        f"warna RGB dan nol file rusak (corrupt = {audit['corrupt_total']}). Resolusi citra bervariasi dari minimum "
        f"{res_min[0]} x {res_min[1]} piksel hingga maksimum {res_max[0]} x {res_max[1]} piksel, dengan resolusi "
        f"median {res_med[0]} x {res_med[1]} piksel. Secara visual, citra bukan foto uang utuh, melainkan potongan "
        "close-up area tanda air (watermark) pecahan Rp 50.000 dan Rp 100.000 yang difoto saat diterawang.",
    )

    folder_rows = []
    for fname in ["100", "50", "100 P", "50 P"]:
        info = audit["folders"][fname]
        folder_rows.append(
            [
                fname,
                info["class_name"],
                info["denomination"],
                str(info["raw_count"]),
                str(info["duplicate_count"]),
                str(info["unique_count"]),
                str(info["num_groups"]),
            ]
        )
    folder_rows.append(
        [
            "Total",
            "2 Kelas",
            "50k & 100k",
            str(audit["raw_total"]),
            str(audit["duplicate_total"]),
            str(audit["clean_total"]),
            str(sum(audit["folders"][f]["num_groups"] for f in ["100", "50", "100 P", "50 P"])),
        ]
    )
    add_styled_table(
        doc,
        "Tabel 2. Deskripsi dan Hasil Audit Duplikasi Dataset Money2 Berdasarkan Hash MD5",
        ["Folder", "Kelas", "Pecahan", "File Mentah", "Duplikat MD5", "Citra Unik", "Lembar/Grup"],
        folder_rows,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_pt=9.5,
    )

    add_subheading(doc, "2.3", "Explore Data (Visualisasi Sampel dan Distribusi)")
    add_body_p(
        doc,
        "Eksplorasi visual memperlihatkan perbedaan fitur citra antara kedua kelas. Pada kategori Asli (folder 100 "
        "dan 50), bayangan potret pahlawan (Soekarno-Hatta pada Rp 100.000 dan Ir. H. Djuanda pada Rp 50.000) serta "
        "angka elektrotype tampak jelas saat diterawang. Sebaliknya, pada kategori Palsu (folder 100 P dan 50 P), "
        "bidang tanda air tampak polos bertekstur kertas kasar tanpa bayangan potret dan cetakan tinta terlihat lebih "
        "buram.",
    )
    add_figure(
        doc,
        RESULTS_DIR / "eda_duplicate_audit.png",
        "Gambar 1. Audit Duplikasi Dataset Money2 Berdasarkan Hash MD5 (360 -> 200 Citra Unik)",
        width_in=5.6,
    )
    add_figure(
        doc,
        RESULTS_DIR / "eda_sample_grid.png",
        "Gambar 2. Sampel Citra Area Watermark Dataset Money2 Setelah Deduplikasi",
        width_in=5.1,
    )

    add_subheading(doc, "2.4", "Kualitas Data")
    add_body_p(
        doc,
        "Hasil audit otomatis menggunakan skrip src/data_audit.py menemukan tiga isu kualitas data penting pada "
        "dataset mentah Money2:",
    )
    add_bullet(
        doc,
        "Dari 180 file pada kelas Palsu (90 file di 100 P dan 90 file di 50 P), terdapat 160 file duplikat identik "
        "berdasarkan hash MD5 (ditandai akhiran '- Copy (2)' hingga '- Copy (9)'). Pada folder 100 P, 10 foto unik "
        "masing-masing digandakan 9 kali; pada folder 50 P, 5 foto lembar 50P_1 digandakan 10 kali dan 5 foto lembar "
        "50P_3 digandakan 8 kali. Hanya 20 foto palsu yang benar-benar unik dari 4 lembar fisik.",
        bold_prefix="Duplikasi massal kelas Palsu: ",
    )
    add_bullet(
        doc,
        "Setelah deduplikasi, distribusi kelas menjadi tidak seimbang dengan rasio 9 : 1, yaitu 180 citra Asli "
        "(36 lembar x 5 foto) berbanding 20 citra Palsu (4 lembar x 5 foto).",
        bold_prefix="Ketidakseimbangan kelas (Severe Class Imbalance): ",
    )
    add_bullet(
        doc,
        "Terdapat dua salah ketik penamaan file pada sumber mentah: file '50_3.5 - Copy (2).jpg' di folder 50 P "
        "yang merupakan foto ke-5 lembar 50P_3, serta file '100_22.jpg' di folder 100 (tanda titik hilang dari "
        "'100_2.2.jpg') yang secara visual identik sebagai bagian dari lembar 100_2.",
        bold_prefix="Salah ketik penamaan grup lembar: ",
    )

    # =========================================================================
    # BAB III. DATA PREPARATION
    # =========================================================================
    add_chapter_heading(doc, "III", "Data Preparation", page_break_before=True)

    add_subheading(doc, "3.1", "Pemilihan dan Pembersihan Data")
    add_body_p(
        doc,
        "Pembersihan dilakukan secara non-destruktif tanpa mengubah folder mentah DATASET/. Setiap file dihitung "
        "hash MD5-nya. Satu salinan representatif untuk setiap hash unik disalin ke folder data/clean/Asli (180 file) "
        "dan data/clean/Palsu (20 file), sementara seluruh 160 duplikat identik disingkirkan dan dicatat di "
        "data/clean/metadata_all_raw.csv. Tidak ada satu pun citra unik yang dihapus.",
    )
    add_body_p(
        doc,
        "Selanjutnya kedua salah ketik nama file dinormalisasi ke ID grup aslinya (50_3 -> 50P_3 pada folder 50 P dan "
        "100_22 -> 100_2 pada folder 100). Setelah normalisasi, seluruh 40 lembar fisik uang kertas di dataset bersih "
        "terverifikasi memiliki tepat 5 foto per lembar (40 x 5 = 200 citra).",
    )

    add_subheading(doc, "3.2", "Pembagian Data (Group-Aware Split)")
    add_body_p(
        doc,
        "Karena setiap lembar uang difoto 5 kali, pembagian acak per gambar berisiko menempatkan lembar yang sama di "
        "data latih dan data uji (group leakage). Oleh karena itu diterapkan Group-Aware Split berdasarkan ID lembar "
        "(group_id) yang diverifikasi nol tumpang tindih baik berdasarkan MD5 maupun group_id. Pada kelas Palsu, "
        "data latih sengaja memuat dua lembar berbeda pecahan dan sisi (100P_2 sisi belakang dan 50P_3 sisi depan) "
        "agar model mempelajari kedua pecahan dan kedua sisi uang palsu, sedangkan 100P_3 menjadi data validasi dan "
        "50P_1 menjadi data uji.",
    )

    split_rows = []
    for sname in ["train", "val", "test"]:
        info = splits["holdout_splits"][sname]
        split_rows.append(
            [
                f"Holdout - {sname.capitalize()}",
                str(info["total"]),
                str(info["Asli"]),
                str(info["Palsu"]),
                str(info["num_groups"]),
                ", ".join(info["palsu_groups"]),
            ]
        )
    for fidx in range(4):
        info = splits["cv_folds"][f"fold_{fidx}"]
        split_rows.append(
            [
                f"4-Fold CV - Fold {fidx}",
                str(info["total"]),
                str(info["Asli"]),
                str(info["Palsu"]),
                str(info["total"] // 5),
                ", ".join(info["palsu_groups"]),
            ]
        )
    add_styled_table(
        doc,
        "Tabel 3. Pembagian Dataset Group-Aware (Holdout Split dan 4-Fold Group CV)",
        ["Skema / Bagian", "Total Citra", "Asli", "Palsu", "Total Lembar", "Grup Uang Palsu"],
        split_rows,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_pt=9.5,
    )
    add_figure(
        doc,
        RESULTS_DIR / "eda_split_distribution.png",
        "Gambar 3. Distribusi Pembagian Dataset Group-Aware (Train, Validation, Test)",
        width_in=5.2,
    )

    add_subheading(doc, "3.3", "Data Preprocessing")
    add_body_p(
        doc,
        "Tahapan preprocessing diimplementasikan secara seragam untuk pelatihan, evaluasi, dan inferensi aplikasi pada "
        "modul src/preprocessing.py:",
    )
    add_bullet(
        doc,
        "Khusus pada skenario eksperimen CLAHE, citra RGB dikonversi ke ruang warna LAB menggunakan OpenCV, lalu "
        "Contrast Limited Adaptive Histogram Equalization (clipLimit = 2.0, tileGridSize = 8 x 8) diterapkan hanya "
        "pada kanal Luminance (L) agar kontras pola tanda air meningkat tanpa mengubah warna asli uang, lalu "
        "dikonversi kembali ke RGB.",
        bold_prefix="Peningkatan Kontras Lokal (CLAHE LAB): ",
    )
    add_bullet(
        doc,
        "Seluruh citra diubah ukurannya menjadi 224 x 224 piksel agar seragam dan sesuai dengan ukuran input "
        "Custom CNN maupun MobileNetV2.",
        bold_prefix="Resize Citra: ",
    )
    add_bullet(
        doc,
        "Hanya diterapkan pada set training meliputi RandomHorizontalFlip (p = 0.5), RandomRotation (+/- 12 derajat), "
        "RandomAffine (translasi +/- 6%, skala 0.92 hingga 1.08), serta ColorJitter (brightness 0.2, contrast 0.2, "
        "saturation 0.1).",
        bold_prefix="Augmentasi Data: ",
    )
    add_bullet(
        doc,
        "Piksel diubah ke tensor [0, 1] dan dinormalisasi dengan mean [0.485, 0.456, 0.406] serta standar deviasi "
        "[0.229, 0.224, 0.225]. Untuk mengatasi rasio kelas 9:1 tanpa menduplikasi file statis, digunakan "
        "WeightedRandomSampler pada DataLoader pelatihan.",
        bold_prefix="Normalisasi & Penyeimbangan Batch: ",
    )
    add_figure(
        doc,
        RESULTS_DIR / "eda_clahe_comparison.png",
        "Gambar 4. Perbandingan Citra RGB Asli vs Preprocessing CLAHE (LAB Color Space)",
        width_in=5.3,
    )

    add_subheading(doc, "3.4", "Data Issue dan Mitigasinya")
    add_body_p(
        doc,
        "Isu utama berupa 160 file duplikat identik, dua typo penamaan grup (50_3.5 dan 100_22), perbedaan resolusi "
        "citra, serta ketidakseimbangan kelas 180 : 20 telah dimitigasi masing-masing melalui deduplikasi MD5, "
        "normalisasi grup, resize terstandar 224 x 224 piksel, Group-Aware Split, augmentasi data latih, dan "
        "WeightedRandomSampler. Meskipun demikian, keterbatasan jumlah variasi fisik uang palsu (hanya 4 lembar) "
        "tetap menjadi batasan inheren dataset yang dipertimbangkan dalam analisis evaluasi.",
    )

    # =========================================================================
    # BAB IV. MODELING
    # =========================================================================
    add_chapter_heading(doc, "IV", "Modeling", page_break_before=True)

    add_subheading(doc, "4.1", "Algoritma / Teknik yang Digunakan")
    add_body_p(
        doc,
        "Pemodelan menggunakan framework PyTorch murni dengan membandingkan dua arsitektur CNN yang masing-masing "
        "diuji pada input RGB Standar dan input CLAHE (total 4 konfigurasi eksperimen pada src/models.py dan "
        "src/train.py):",
    )
    add_bullet(
        doc,
        "Arsitektur CNN 4 blok yang dibangun dari awal, terdiri atas 4 lapisan Conv2d (filter 32, 64, 128, 256; "
        "kernel 3 x 3; padding 1), masing-masing diikuti BatchNorm2d, ReLU, dan MaxPool2d (2 x 2). Peta fitur "
        "diringkas oleh AdaptiveAvgPool2d (1 x 1) lalu masuk ke classifier (Dropout 0.4, Linear 256 -> 64, ReLU, "
        "Dropout 0.3, Linear 64 -> 2). Total parameter sebanyak 405.474.",
        bold_prefix="CustomWatermarkCNN: ",
    )
    add_bullet(
        doc,
        "Model Transfer Learning dengan bobot pra-latih ImageNet (MobileNet_V2_Weights.DEFAULT). Lapisan awal "
        "backbone dibekukan (statistik BatchNorm2d lapisan beku dipertahankan pada mode eval agar stabil pada batch "
        "kecil), 4 blok fitur terakhir dibuka untuk fine-tuning, dan lapisan klasifikasi diganti menjadi Dropout(0.3) "
        "dan Linear(1280 -> 2). Total parameter sebanyak 2.226.434.",
        bold_prefix="MobileNetV2 (Transfer Learning): ",
    )

    add_styled_table(
        doc,
        "Tabel 4. Konfigurasi Arsitektur dan Hyperparameter Empat Eksperimen CNN",
        ["Eksperimen", "Arsitektur", "Preprocessing", "Parameter", "LR", "Epoch Maks (Patience)", "Batch Size"],
        [
            ["custom_cnn_rgb", "CustomWatermarkCNN", "RGB Standar", "405.474", "0.001", "22 (7)", "16"],
            ["custom_cnn_clahe", "CustomWatermarkCNN", "CLAHE (LAB)", "405.474", "0.001", "22 (7)", "16"],
            ["mobilenet_v2_rgb", "MobileNetV2", "RGB Standar", "2.226.434", "0.0003", "16 (5)", "16"],
            ["mobilenet_v2_clahe", "MobileNetV2", "CLAHE (LAB)", "2.226.434", "0.0003", "16 (5)", "16"],
        ],
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.CENTER,
        ],
        font_pt=9.0,
    )

    add_subheading(doc, "4.2", "Proses Pembagian Dataset, Pelatihan Model, dan Validasi")
    add_body_p(
        doc,
        "Seluruh eksperimen dilatih menggunakan CrossEntropyLoss(label_smoothing = 0.05), optimizer AdamW "
        "(weight_decay = 1e-4), serta scheduler CosineAnnealingLR dengan random seed tetap (SEED = 42) agar hasil "
        "dapat direproduksi. Pemilihan bobot model terbaik pada setiap epoch menggunakan kriteria Validation Macro "
        "F1-Score tertinggi (memecah seri dengan Validation Loss terendah), bukan sekadar akurasi mentah, untuk "
        "mencegah bias ke kelas mayoritas (Asli).",
    )
    add_body_p(
        doc,
        "Selain pengujian pada Holdout Split (Train 130, Val 35, Test 35) yang menyimpan seluruh bobot model ke "
        "folder models/, setiap konfigurasi juga divalidasi menggunakan 4-Fold Group Cross-Validation (maksimum 14 "
        "epoch, patience 5 per fold) sehingga seluruh 200 citra unik (40 lembar uang) dievaluasi secara out-of-fold "
        "tanpa kebocoran data.",
    )

    # =========================================================================
    # BAB V. EVALUATION
    # =========================================================================
    add_chapter_heading(doc, "V", "Evaluation", page_break_before=True)

    add_subheading(doc, "5.1", "Hasil Pengujian Kuantitatif")
    add_body_p(
        doc,
        "Hasil pengujian empat konfigurasi model pada Holdout Test (n = 35) dan gabungan 4-Fold Group "
        "Cross-Validation (n = 200) ditampilkan pada Tabel 5 dan Tabel 6. Seluruh angka diambil langsung dari "
        "results/experiment_summary.csv dan telah diverifikasi ulang secara independen tanpa selisih perhitungan.",
    )

    t5_rows = []
    t6_rows = []
    for _, row in summary_df.iterrows():
        t5_rows.append(
            [
                row["model"],
                f"{int(row['best_epoch'])}",
                f"{row['train_time_sec']:.2f} s",
                f"{row['val_acc'] * 100:.2f}%",
                f"{row['val_f1_macro']:.4f}",
                f"{row['test_acc'] * 100:.2f}%",
                f"{row['test_f1_macro']:.4f}",
                f"{row['test_recall_palsu'] * 100:.2f}%",
                f"{row['test_roc_auc']:.4f}",
            ]
        )
        t6_rows.append(
            [
                row["model"],
                f"{row['cv4_acc'] * 100:.2f}%",
                f"{row['cv4_precision_macro']:.4f}",
                f"{row['cv4_recall_macro']:.4f}",
                f"{row['cv4_f1_macro']:.4f}",
                f"{row['cv4_precision_palsu'] * 100:.2f}%",
                f"{row['cv4_recall_palsu'] * 100:.2f}%",
                f"{row['cv4_f1_palsu']:.4f}",
                f"{row['cv4_roc_auc']:.4f}",
            ]
        )

    add_styled_table(
        doc,
        "Tabel 5. Hasil Evaluasi Empat Konfigurasi Model pada Holdout Test (n = 35)",
        ["Model", "Best Ep", "Waktu", "Val Acc", "Val F1", "Test Acc", "Test F1", "Rec Palsu", "AUC"],
        t5_rows,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.CENTER,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        font_pt=8.5,
    )
    add_styled_table(
        doc,
        "Tabel 6. Hasil Evaluasi Gabungan 4-Fold Group Cross-Validation (n = 200)",
        ["Model", "Acc", "Prec (M)", "Rec (M)", "Macro F1", "Prec Palsu", "Rec Palsu", "F1 Palsu", "ROC-AUC"],
        t6_rows,
        col_alignments=[
            WD_ALIGN_PARAGRAPH.LEFT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
            WD_ALIGN_PARAGRAPH.RIGHT,
        ],
        font_pt=8.5,
    )

    add_figure(
        doc,
        RESULTS_DIR / "eval_training_curves.png",
        "Gambar 5. Grafik Training dan Validation Accuracy serta Loss (Group-Aware Holdout)",
        width_in=5.4,
    )
    add_figure(
        doc,
        RESULTS_DIR / "eval_cm_holdout.png",
        "Gambar 6. Confusion Matrix Empat Konfigurasi Model pada Holdout Test (n = 35)",
        width_in=5.1,
    )
    add_figure(
        doc,
        RESULTS_DIR / "eval_cm_cv4.png",
        "Gambar 7. Confusion Matrix Gabungan 4-Fold Group Cross-Validation (n = 200)",
        width_in=5.1,
    )
    add_figure(
        doc,
        RESULTS_DIR / "eval_model_comparison.png",
        "Gambar 8. Perbandingan Performa Empat Konfigurasi Model pada 4-Fold Group CV (n = 200)",
        width_in=5.5,
    )

    add_subheading(doc, "5.2", "Analisis Perbandingan Model, Pengaruh CLAHE, dan Grad-CAM")
    add_bullet(
        doc,
        "MobileNetV2 (RGB) memperoleh performa terbaik pada 4-Fold Group CV dengan Accuracy 100,00% (180 TN, 0 FP, "
        "0 FN, 20 TP), Macro F1 1,0000, dan ROC-AUC 1,0000, serta waktu latih sekitar 3 hingga 4 kali lebih cepat "
        "(25,34 detik dibanding 72,11 hingga 117,59 detik pada Custom CNN). Model ini otomatis disalin sebagai "
        "models/best_model.pt dan digunakan sebagai model default pada aplikasi Streamlit.",
        bold_prefix="Keunggulan Transfer Learning (MobileNetV2): ",
    )
    add_bullet(
        doc,
        "Secara visual CLAHE sangat membantu mata manusia memperjelas bayangan tanda air (Gambar 4). Namun pada "
        "pengujian CNN di ambang batas 0,50, input RGB Standar sedikit lebih baik daripada CLAHE pada kedua "
        "arsitektur: MobileNetV2 (RGB) 100,00% vs MobileNetV2 (CLAHE) 99,50% (1 false negative pada Fold 1), dan "
        "Custom CNN (RGB) 94,00% (12 false positive) vs Custom CNN (CLAHE) 92,50% (15 false positive). Penguatan "
        "kontras lokal CLAHE ikut menonjolkan tekstur serat kertas pada beberapa uang asli yang lusuh. Meski "
        "demikian, ROC-AUC kedua model CLAHE mencapai 0,9997 hingga 1,0000 yang menandakan pemisahan probabilitas "
        "tetap baik.",
        bold_prefix="Evaluasi Pengaruh CLAHE: ",
    )
    add_bullet(
        doc,
        "Custom CNN (RGB dan CLAHE) mencapai Recall kelas Palsu 100,00% (20/20 uang palsu terdeteksi, nol false "
        "negative), namun menghasilkan 12 hingga 15 false positive pada uang asli karena harus mempelajari ekstraktor "
        "fitur tekstur dari nol dengan data latih terbatas.",
        bold_prefix="Perilaku Custom CNN: ",
    )
    add_bullet(
        doc,
        "Visualisasi Grad-CAM pada Gambar 9 menunjukkan bahwa untuk citra uang Asli, MobileNetV2 (RGB) memusatkan "
        "aktivasi tepat pada bayangan potret pahlawan dan angka elektrotype; sedangkan untuk citra Palsu, aktivasi "
        "terpusat pada area tengah kertas yang polos tanpa tanda air.",
        bold_prefix="Interpretabilitas Grad-CAM: ",
    )
    add_figure(
        doc,
        RESULTS_DIR / "eval_gradcam_samples.png",
        "Gambar 9. Visualisasi Area Fokus Model (Grad-CAM) pada Sampel Holdout Test",
        width_in=4.3,
    )

    add_subheading(doc, "5.3", "Keterbatasan Model dan Dataset")
    add_body_p(
        doc,
        "Hasil akurasi tinggi (99,50% hingga 100,00%) harus ditafsirkan secara kritis dan jujur secara akademis. "
        "Pertama, dataset Money2 hanya memiliki 20 citra unik uang palsu yang berasal dari 4 lembar fisik (rasio 9:1 "
        "terhadap 180 citra asli), sehingga 1 lembar uang palsu mewakili 25% populasi kelas Palsu dan variasi jenis "
        "uang palsu berkualitas tinggi yang mencetak tiruan tanda air belum terwakili. Kedua, sistem hanya dirancang "
        "untuk foto close-up area tanda air pecahan Rp 50.000 dan Rp 100.000 saat diterawang, bukan foto uang utuh "
        "atau pecahan lain. Ketiga, klasifikasi berbasis kamera RGB tidak dapat menggantikan pengujian keaslian "
        "resmi Bank Indonesia yang juga memeriksa tekstur cetak intaglio (diraba), tinta fluoresensi UV, dan unsur "
        "magnetik.",
    )

    # =========================================================================
    # BAB VI. DEPLOYMENT
    # =========================================================================
    add_chapter_heading(doc, "VI", "Deployment", page_break_before=True)

    add_subheading(doc, "6.1", "Implementasi Aplikasi Web Streamlit")
    add_body_p(
        doc,
        "Model terlatih dideploy menjadi aplikasi web interaktif lokal menggunakan Streamlit pada berkas "
        "PCD_PROJECT/app/streamlit_app.py dengan konfigurasi tema pada .streamlit/config.toml. Aplikasi dapat "
        "dijalankan langsung pada komputer Windows melalui PowerShell dengan perintah:",
    )
    p_cmd = doc.add_paragraph()
    p_cmd.paragraph_format.left_indent = Inches(0.35)
    p_cmd.paragraph_format.space_before = Pt(2)
    p_cmd.paragraph_format.space_after = Pt(8)
    r_cmd = p_cmd.add_run("cd C:\\Users\\USER\\Downloads\\PCD\\PCD_PROJECT\npython -m streamlit run app/streamlit_app.py")
    r_cmd.font.name = "Consolas"
    r_cmd.font.size = Pt(10.0)

    add_body_p(
        doc,
        "Aplikasi terdiri atas sidebar pengaturan inferensi dan tiga tab fungsional yang seluruhnya terhubung ke "
        "model dan artefak hasil eksperimen sebenarnya:",
    )
    add_bullet(
        doc,
        "Pengguna dapat mengunggah foto area watermark uang (JPG/PNG) atau memilih langsung sampel dari Holdout Test "
        "yang belum pernah dilihat model saat training. Sidebar memungkinkan pemilihan salah satu dari 4 model "
        "terlatih (default: MobileNetV2 RGB sebagai model terbaik), pengaturan ambang batas klasifikasi Palsu "
        "(0,10 hingga 0,90), serta pengaktifan visualisasi Grad-CAM. Sistem menangani kondisi kosong (empty state), "
        "proses inferensi (loading state), dan berkas rusak/tidak valid (error state), lalu menampilkan hasil "
        "prediksi, confidence score (%), rincian probabilitas Asli vs Palsu, citra input, citra input model, serta "
        "peta fokus Grad-CAM.",
        bold_prefix="Tab 1 - Uji Klasifikasi: ",
    )
    add_bullet(
        doc,
        "Menampilkan tabel perbandingan metrik aktual (experiment_summary.csv) serta seluruh grafik evaluasi "
        "(perbandingan model, Confusion Matrix, kurva loss/accuracy, dan sampel Grad-CAM).",
        bold_prefix="Tab 2 - Hasil Eksperimen & Evaluasi: ",
    )
    add_bullet(
        doc,
        "Menampilkan bukti audit 160 duplikat MD5, tabel pembagian Group-Aware, grafik perbandingan CLAHE, serta "
        "penjelasan keterbatasan sistem.",
        bold_prefix="Tab 3 - Ringkasan Dataset & Keterbatasan: ",
    )

    add_subheading(doc, "6.2", "Hasil Verifikasi Operasional Aplikasi")
    add_body_p(
        doc,
        "Seluruh komponen inti aplikasi telah diuji dan terverifikasi berfungsi: pembacaan berkas gambar JPG unggahan "
        "berhasil, berkas rusak tertangkap dengan pesan error informatif, keempat model terlatih berhasil melakukan "
        "inferensi dan menghasilkan peta Grad-CAM 224 x 224 x 3 tanpa error, seluruh modul Python lolos kompilasi, "
        "dan server lokal Streamlit terverifikasi hidup merespons HTTP 200 OK pada endpoint /_stcore/health dan /.",
    )

    # =========================================================================
    # DAFTAR PUSTAKA
    # =========================================================================
    add_chapter_heading(doc, "VII", "Daftar Pustaka", page_break_before=True)
    refs = [
        "Harsani, P., Muhammad, M., & Negara, T. P. (2024). Identifikasi Citra untuk Membedakan Uang Asli dan Palsu "
        "Menggunakan Algoritma Convolutional Neural Network (CNN). Jurnal Sains dan Teknologi, 13(2), 328-337. "
        "https://doi.org/10.23887/jstundiksha.v13i2.83416",
        "Hashimatul Zaria. (2023). Money2 Dataset (Indonesian Rupiah Banknote Watermark Dataset). Kaggle. "
        "https://www.kaggle.com/datasets/hashimatulzaria/money2",
        "Sandler, M., Howard, A., Zhu, M., Zhmoginov, A., & Chen, L.-C. (2018). MobileNetV2: Inverted Residuals and "
        "Linear Bottlenecks. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR), "
        "4510-4520.",
        "Selvaraju, R. R., Cogswell, M., Das, A., Vedantam, R., Parikh, D., & Batra, D. (2017). Grad-CAM: Visual "
        "Explanations from Deep Networks via Gradient-Based Localization. Proceedings of the IEEE International "
        "Conference on Computer Vision (ICCV), 618-626.",
        "Zuiderveld, K. (1994). Contrast Limited Adaptive Histogram Equalization. Graphics Gems IV, Academic Press, "
        "474-485.",
    ]
    for ref in refs:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.4)
        p.paragraph_format.first_line_indent = Inches(-0.4)
        p.paragraph_format.line_spacing = 1.35
        p.paragraph_format.space_after = Pt(6)
        r = p.add_run(ref)
        set_run_font(r, size_pt=11.0, bold=False)

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(OUTPUT_PATH))
    print(f"Saved Word report to: {OUTPUT_PATH} ({OUTPUT_PATH.stat().st_size:,} bytes)")


if __name__ == "__main__":
    build_report()
