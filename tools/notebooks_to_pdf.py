"""Notebooks PDF: cover page + the five executed notebooks, with page numbers."""
import asyncio, glob, pypdf
from playwright.async_api import async_playwright
D = "/tmp/har/nbpdf"; FONT = "/usr/share/fonts/opentype/inter/"
NB = [("01", "Data and exploration", "Class balance, raw signal examples, t-SNE and k-means."),
      ("02", "Feature-based models", "Perceptron, ridge, k-NN, linear and kernel SVMs, MLP, trees and ensembles, PCA/LDA: every parameter sweep."),
      ("03", "Sequence models on raw signals", "1-D CNN, LSTM, simple RNN and an echo-state reservoir: every parameter sweep."),
      ("04", "Extras beyond the course", "MiniRocket, data augmentation including phone rotation, and learning curves."),
      ("05", "Final test and figures", "Best setting per method from validation only, one test on the 9 held-out people, statistics, figures, app model export.")]
CSS = "pre, .highlight pre, .jp-OutputArea-output pre { white-space: pre-wrap !important; word-break: break-word !important; overflow-wrap: anywhere !important; } .jp-Cell, .jp-InputArea, .jp-CodeMirrorEditor, .highlight { max-width: 100% !important; overflow: visible !important; } .jp-InputPrompt, .jp-OutputPrompt { min-width: 0 !important; width: 52px !important; font-size: 10px !important; } body { font-size: 12px !important }"
FOOT = '<div style="font-family:sans-serif;font-size:7.5pt;color:#94a3b8;width:100%;padding:0 12mm;display:flex;justify-content:space-between"><span>SYDE 522 Final Project · Notebooks</span><span>Ahmed Hesham Desoky · <span class="pageNumber"></span></span></div>'
rows = "".join(f'<tr><td class="n">{n}</td><td><b>{t}</b><br><span>{s}</span></td></tr>' for n, t, s in NB)
cover = f"""<html><head><style>@font-face {{ font-family: Inter; src: url(file://{FONT}Inter-Regular.otf) }} @font-face {{ font-family: Inter; font-weight: 700; src: url(file://{FONT}Inter-Bold.otf) }}
body {{ font-family: Inter; color: #1e293b; padding: 30mm 22mm }} h1 {{ font-size: 28pt; margin: 6px 0 }} .k {{ color: #0284c7; letter-spacing: .1em; font-size: 10pt; font-weight: 700 }}
table {{ margin-top: 18mm; border-collapse: collapse; width: 100% }} td {{ padding: 10px 8px; border-bottom: 1px solid #e2e8f0; vertical-align: top; font-size: 11.5pt }} td span {{ color: #64748b; font-size: 10pt }}
.n {{ font-size: 20pt; font-weight: 700; color: #0284c7; width: 18mm }} .who {{ margin-top: 10mm; font-size: 12pt }} .note {{ margin-top: 14mm; color: #64748b; font-size: 9.5pt }}</style></head><body>
<div class="k">SYDE 522 FINAL PROJECT · CODE</div><h1>Notebooks with outputs</h1>
<div style="font-size:13pt;color:#475569">Recognising the activities of new people from smartphone sensors</div>
<div class="who"><b>Ahmed Hesham Desoky</b> · ahdesoky@uwaterloo.ca · University of Waterloo · Fall 2026</div>
<table>{rows}</table>
<p class="note">Every notebook was run from top to bottom; the outputs shown are from that run. Source and result files: github.com/aiiitsh/syde522-har</p></body></html>"""
open(f"{D}/cover.html", "w").write(cover)
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox", "--allow-file-access-from-files"])
        pg = await b.new_page(); await pg.goto(f"file://{D}/cover.html"); await pg.wait_for_timeout(400)
        await pg.pdf(path=f"{D}/cover.pdf", format="Letter", print_background=True)
        for h in sorted(glob.glob(f"{D}/0*.html")):
            pg = await b.new_page(); await pg.goto("file://" + h, wait_until="load"); await pg.add_style_tag(content=CSS); await pg.wait_for_timeout(1200)
            await pg.pdf(path=h.replace(".html", ".pdf"), format="Letter", print_background=True, display_header_footer=True,
                         header_template="<span></span>", footer_template=FOOT, margin={"top": "12mm", "bottom": "14mm", "left": "10mm", "right": "10mm"})
        await b.close()
    w = pypdf.PdfWriter(); w.append(f"{D}/cover.pdf", outline_item="Cover")
    for (n, t, _), f in zip(NB, sorted(glob.glob(f"{D}/0*.pdf"))): w.append(f, outline_item=f"{n} {t}")
    w.write(f"{D}/SYDE522_Final_Project_Notebooks_Ahmed_Hesham_Desoky.pdf")
asyncio.run(main()); print("ok")
