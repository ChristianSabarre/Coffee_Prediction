"""
Convert an ISO-Strict OOXML .docx to the Transitional flavour.

The IEEE conference template ships as Strict OOXML, which uses the
purl.oclc.org/ooxml/* namespaces. python-docx (and a good deal of other
tooling) only understands the Transitional schemas.openxmlformats.org/*
namespaces. The two flavours are identical in structure for everything we
touch, so a namespace rewrite across every part is enough.

    python simple/src/strict_to_transitional.py in.docx out.docx
"""
import shutil
import sys
import zipfile

MAP = [
    (b"http://purl.oclc.org/ooxml/wordprocessingml/main",
     b"http://schemas.openxmlformats.org/wordprocessingml/2006/main"),
    (b"http://purl.oclc.org/ooxml/drawingml/wordprocessingDrawing",
     b"http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"),
    (b"http://purl.oclc.org/ooxml/drawingml/main",
     b"http://schemas.openxmlformats.org/drawingml/2006/main"),
    (b"http://purl.oclc.org/ooxml/officeDocument/relationships",
     b"http://schemas.openxmlformats.org/officeDocument/2006/relationships"),
    (b"http://purl.oclc.org/ooxml/officeDocument/docPropsVTypes",
     b"http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes"),
    (b"http://purl.oclc.org/ooxml/officeDocument/extendedProperties",
     b"http://schemas.openxmlformats.org/officeDocument/2006/extended-properties"),
    (b"http://purl.oclc.org/ooxml/officeDocument/customXml",
     b"http://schemas.openxmlformats.org/officeDocument/2006/customXml"),
    (b"http://purl.oclc.org/ooxml/officeDocument/math",
     b"http://schemas.openxmlformats.org/officeDocument/2006/math"),
]


def convert(src, dst):
    zin = zipfile.ZipFile(src)
    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            data = zin.read(item.filename)
            if item.filename.endswith((".xml", ".rels")):
                for a, b in MAP:
                    data = data.replace(a, b)
            zout.writestr(item, data)
    zin.close()
    print(f"{src} -> {dst}")


if __name__ == "__main__":
    convert(sys.argv[1], sys.argv[2])
