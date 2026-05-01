#!/usr/bin/env python3
"""Generate a 35-page academic project report as a Word document (.docx)."""
import os
import sys

# Ensure script directory is on path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from report_builder import setup_doc, add_page_numbers, reset_fig
from report_sections import (
    build_cover, build_certificate, build_declaration,
    build_supervisor_cert, build_acknowledgement, build_toc,
    build_figures_list, build_acronyms, build_abstract,
    build_ch1, build_ch2, build_ch3, build_ch4, build_ch5,
    build_ch6, build_references,
)


def main():
    reset_fig()
    doc = setup_doc()

    # Front matter (pages 1-8)
    build_cover(doc)
    build_certificate(doc)
    build_declaration(doc)
    build_supervisor_cert(doc)
    build_acknowledgement(doc)
    build_toc(doc)
    build_figures_list(doc)
    build_acronyms(doc)

    # Main content (pages 9-35)
    build_abstract(doc)
    build_ch1(doc)
    build_ch2(doc)
    build_ch3(doc)
    build_ch4(doc)
    build_ch5(doc)
    build_ch6(doc)
    build_references(doc)

    # Page numbers
    add_page_numbers(doc)

    # Save
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "report.docx")
    doc.save(out)
    print(f"Report generated: {out} (estimated ~35 pages)")


if __name__ == "__main__":
    main()
