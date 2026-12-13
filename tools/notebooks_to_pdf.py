import asyncio, glob, pypdf
from playwright.async_api import async_playwright
async def main():
    async with async_playwright() as p:
        b = await p.chromium.launch(executable_path="/usr/bin/google-chrome", args=["--no-sandbox"])
        for h in sorted(glob.glob("/tmp/har/nbpdf/0*.html")):
            pg = await b.new_page(); await pg.goto("file://" + h, wait_until="load"); await pg.add_style_tag(content="pre, .highlight pre, .jp-OutputArea-output pre { white-space: pre-wrap !important; word-break: break-word !important; overflow-wrap: anywhere !important; } .jp-Cell, .jp-InputArea, .jp-CodeMirrorEditor, .highlight { max-width: 100% !important; overflow: visible !important; }"); await pg.wait_for_timeout(1500)
            await pg.pdf(path=h.replace(".html", ".pdf"), format="Letter", print_background=True, margin={"top": "12mm", "bottom": "12mm", "left": "10mm", "right": "10mm"})
        await b.close()
    w = pypdf.PdfWriter()
    for f in sorted(glob.glob("/tmp/har/nbpdf/0*.pdf")):
        w.append(f, outline_item=f.split("/")[-1][:-4])
    w.write("/tmp/har/nbpdf/SYDE522_Final_Project_Notebooks_Ahmed_Hesham_Desoky.pdf")
asyncio.run(main())
