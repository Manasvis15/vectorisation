# Day 1 – Ingestion & profiling

## Dataset (sample)
- 100 PDFs, ~3,250 pages, 15 folders
- ~53% of pages have a text layer
- ~1,430 pages (44%) are true full-page scans (img_coverage > 0.8) -> OCR workload
- Scan DPI: median 400, 75% at 300-400, min 102

## Findings
- 10 folders are 100% scans (certificates, tables, hull/machinery/electric drawings)
- "1. Basic" is ~96% digital text -> no OCR needed
- "Image and Text" and "Pressure Tests" are scans WITH an old OCR layer -> don't trust it, re-OCR and compare
- Some CAD sheets are too large to render at 300 DPI -> need tiling
- Uppercase .PDF extensions exist -> match case-insensitively

## Routing rule
is_scan -> OCR, else -> extract text layer

## Sample
511 pages, max 50 per folder, 300 DPI PNGs (large sheets capped at 10k px)
