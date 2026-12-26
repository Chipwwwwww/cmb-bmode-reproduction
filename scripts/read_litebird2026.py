"""Noise levels of the 12 LiteBIRD bands of 2026 from the vector graphic of arXiv:2607.25285 (LiteBIRD Collaboration, "LiteBIRD Mission Overview after Mission Reformation"), Fig. 2.
The bars give the map depth in uK_RJ arcmin on a logarithmic axis.  Their tops are read from the drawing commands of the PDF, calibrated with the grid lines at 0.1, 1, 10 and 100, and
converted to uK_CMB arcmin at the band centre.  Checks: the edges of the bars agree with the frequency ranges printed next to the figure, and the inverse-variance total agrees with the
2.5 uK_CMB arcmin of Table 2.  The authors call this an example configuration; the numbers are not final.
usage: python scripts/read_litebird2026.py      (downloads the e-print, 3 MB, into data/raw/litebird2026/, not in git; compares with data/instruments/bands.csv)"""
import csv, hashlib, io, pathlib, re, sys, tarfile, urllib.request, zlib
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
URL, FIGURE = "https://export.arxiv.org/e-print/2607.25285", "figures/LiteBIRD_pol_rms_sens-5.pdf"
SHA256 = "bfa66195ef21d6c44e1beccdfbf5b3ea00cee2ec79800e431f5d430543e2a712"
BANDS = {40: (34.0, 46.0), 50: (42.5, 57.5), 61: (51.9, 70.2), 77: (65.5, 88.6), 94: (79.9, 108.1), 118: (100.3, 135.7), 145: (123.3, 166.8), 182: (154.7, 209.3), 217: (184.5, 249.6), 280: (238.0, 322.0),
         334: (283.9, 384.1), 402: (355.8, 448.2)}                                                                                    # printed in the paper (GHz)


def figure():
    path = ROOT / "data" / "raw" / "litebird2026" / "sensitivity.pdf"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(URL, headers={"User-Agent": "research-literature-client/1.0"})
        with tarfile.open(fileobj=io.BytesIO(urllib.request.urlopen(request, timeout=120).read())) as tar:
            path.write_bytes(tar.extractfile(next(m for m in tar.getmembers() if m.name.endswith(FIGURE))).read())
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA256:
        sys.exit("the figure differs from the one that was read; check the new version of the paper")
    return data


def drawing(data):
    """Longest content stream of the PDF."""
    out = []
    for m in re.finditer(rb"stream\r?\n", data):
        try:
            out.append(zlib.decompress(data[m.end():data.find(b"endstream", m.end())]))
        except zlib.error:
            pass
    return max(out, key=len).decode("latin1")


def read(data):
    """{band centre: map depth in uK_RJ arcmin}."""
    text, n = drawing(data), r"(-?[\d.]+)"
    grid = np.array(sorted({float(y) for x0, y, x1, y1 in re.findall(rf"0\.6901960784 G /DeviceRGB cs\s+{n} {n} m\s+{n} {n} l\s+S", text) if y == y1}))                 # the grey lines
    assert grid.size == 4 and np.ptp(np.diff(grid)) < 0.01                                                                            # equally spaced decades
    height = np.polyfit(grid, [-1, 0, 1, 2], 1)
    boxes = re.findall(rf"{n} {n} m\s+{n} {n} l\s+{n} {n} l\s+{n} {n} l\s+h", text)
    bars = sorted((float(b[0]), float(b[2]), float(b[5])) for b in boxes if float(b[1]) < -1e4)
    edges = np.array(list(BANDS.values()))
    assert len(bars) == len(BANDS)
    x = np.array([b[:2] for b in bars])
    axis = np.polyfit(x.ravel(), np.log(edges.ravel()), 1)
    assert np.max(abs(np.exp(np.polyval(axis, x)) / edges - 1)) < 1e-3
    return {f: float(10 ** np.polyval(height, b[2])) for f, b in zip(BANDS, bars)}


def main():
    from bmode_hide.sed import rj_to_cmb
    table = {float(r["nu_ghz"]): float(r["noise_uk_arcmin"]) for r in csv.DictReader(open(ROOT / "data" / "instruments" / "bands.csv", encoding="utf-8")) if r["instrument"] == "litebird2026"}
    total, bad = 0.0, 0
    for nu, depth in read(figure()).items():
        value = depth * float(rj_to_cmb(nu))
        total += value ** -2
        bad += abs(table.get(nu, 0.0) / value - 1) > 6e-4
        print(f"{nu:4d} GHz  {depth:9.4f} uK_RJ arcmin  {value:9.4f} uK_CMB arcmin   table {table.get(nu, float('nan')):8.4g}")
    print(f"inverse-variance total {total ** -0.5:.3f} uK_CMB arcmin (Table 2 of the paper: 2.5)")
    sys.exit(bad and "data/instruments/bands.csv does not agree")


if __name__ == "__main__":
    main()
