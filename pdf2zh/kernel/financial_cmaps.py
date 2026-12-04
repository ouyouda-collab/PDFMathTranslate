"""Restore missing Identity-H maps for three identified embedded font subsets."""
from hashlib import sha256

# Each position is a CID in the embedded subset. An underscore is unused.
SUBSETS = {
    '7359d3c92ba94965ce811f6b35d6ff58b7d36a4238cccaf243816377e57e5c61': '_SEC_RIT AND___O__ashingto’_20_4_F1-_LP3(d)refcly_umb__Vv_pB_xw_qYk___,_—',
    '3bce84d9f7a331d0b2e977acf9989c9c33a4512ce73f06c71dea7dcabe6804df': '_Comn Stck,wihuparvlesd$.25N__xgIbyf-R40AOq13()9j_DFT__P__:L__87M6z___—__B____G',
    'f38174fab245732798a6eb4476610069bda4b0d789de82d21667de5b1aceec86': '_ ',
}


def restore_financial_cmaps(doc):
    for xref in {font[0] for page in doc for font in page.get_fonts()
                 if font[1] == "cid" and font[5] == "Identity-H"}:
        if doc.xref_get_key(xref, "ToUnicode")[0] != "null":
            continue
        mapping = SUBSETS.get(sha256(doc.extract_font(xref)[3]).hexdigest())
        if not mapping:
            continue
        pairs = [f"<{cid:04x}> <{ord(char):04x}>" for cid, char in enumerate(mapping) if char != "_"]
        cmap = ["/CIDInit /ProcSet findresource begin 12 dict begin begincmap",
                "/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def",
                "/CMapName /Recovered-UCS def /CMapType 2 def",
                "1 begincodespacerange <0000> <ffff> endcodespacerange",
                f"{len(pairs)} beginbfchar", *pairs, "endbfchar endcmap",
                "CMapName currentdict /CMap defineresource pop end end"]
        target = doc.get_new_xref()
        doc.update_object(target, "<<>>")
        doc.update_stream(target, "\n".join(cmap).encode("ascii"))
        doc.xref_set_key(xref, "ToUnicode", f"{target} 0 R")
