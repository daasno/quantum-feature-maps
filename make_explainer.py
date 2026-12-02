"""Builds explainer.html: a plain-language walkthrough of the paper with hand-drawn SVG diagrams and to-scale charts."""
import json, math
import numpy as np

D = json.load(open("/tmp/claude-1000/-home-saad-Desktop-quantum-feature-maps/cac38054-83c8-456f-a68d-27cea06a2bcf/scratchpad/plotdata.json"))
PI = math.pi


def poly(pts, cls, extra=""):
    return f'<polyline class="{cls}" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in pts)}" {extra}/>'


def axis_map(x0, x1, X0, X1):
    return lambda v: X0 + (v - x0) / (x1 - x0) * (X1 - X0)


# ---------------- D1: Gram encoding ----------------
def d_encoding():
    a = ["a₁", "a₂", "a₃", "a₄"]
    s = ['<svg viewBox="0 0 640 230" role="img" aria-label="A feature vector of four numbers becomes a four by four image whose pixel in row i, column j is g of a_i plus a_j.">',
         '<defs><marker id="ar1" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="fill-ink"/></marker></defs>']
    for i, t in enumerate(a):
        y = 30 + i * 44
        s.append(f'<rect x="40" y="{y}" width="64" height="36" rx="4" class="box"/><text x="72" y="{y+23}" class="t" text-anchor="middle">{t}</text>')
    s.append('<text x="72" y="215" class="cap" text-anchor="middle">feature vector</text>')
    s.append('<line x1="122" y1="105" x2="232" y2="105" class="ln" marker-end="url(#ar1)"/><text x="177" y="94" class="cap" text-anchor="middle">every pair i, j</text>')
    shades = [0.18, 0.35, 0.55, 0.8]
    for i in range(4):
        for j in range(4):
            x, y = 250 + j * 44, 22 + i * 44
            op = 0.12 + 0.2 * (i + j)
            hl = (i == 1 and j == 2)
            s.append(f'<rect x="{x}" y="{y}" width="40" height="40" rx="3" class="{"cell-hl" if hl else "cell"}" style="fill-opacity:{min(op,0.95):.2f}"/>')
    s.append('<text x="338" y="215" class="cap" text-anchor="middle">image G (one pixel per pair)</text>')
    s.append('<line x1="358" y1="86" x2="452" y2="86" class="ln-acc" marker-end="url(#ar1)"/>')
    s.append('<rect x="460" y="58" width="164" height="58" rx="6" class="box-acc"/><text x="542" y="84" class="t" text-anchor="middle">G₂₃ = g(a₂ + a₃)</text><text x="542" y="104" class="cap" text-anchor="middle">x = a₂ + a₃ ∈ [0, π]</text>')
    s.append('<text x="542" y="150" class="cap" text-anchor="middle">g comes from the quantum circuit</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------- D2: circuit ----------------
def d_circuit():
    s = ['<svg viewBox="0 0 680 170" role="img" aria-label="One qubit starts in zero, passes through trainable gates W alternating with n copies of the data gate S of x, and is measured to give g of x.">']
    s.append('<text x="18" y="79" class="t">|0⟩</text><line x1="52" y1="74" x2="600" y2="74" class="wire"/>')
    xs = [70, 150, 230, 310, 400, 480]
    labels = ["W", "S(x)", "W", "S(x)", "…", "W"]
    for x, l in zip(xs, labels):
        if l == "…":
            s.append(f'<text x="{x+22}" y="80" class="t" text-anchor="middle">· · ·</text>'); continue
        cls = "gate-acc" if l == "S(x)" else "gate"
        w = 60 if l == "S(x)" else 44
        s.append(f'<rect x="{x}" y="52" width="{w}" height="44" rx="5" class="{cls}"/><text x="{x+w/2}" y="80" class="t" text-anchor="middle">{l}</text>')
    s.append('<rect x="560" y="52" width="48" height="44" rx="5" class="gate"/><path d="M570,84 A14,14 0 0 1 598,84" class="ln"/><line x1="584" y1="84" x2="596" y2="64" class="ln"/>')
    s.append('<text x="630" y="70" class="t">g(x)</text><text x="630" y="90" class="cap">= ⟨Z⟩</text>')
    s.append('<path d="M150,112 L150,122 L440,122 L440,112" class="ln"/><text x="295" y="142" class="cap" text-anchor="middle">data gate S(x) = e^(−ixZ/2), repeated n times</text>')
    s.append('<text x="92" y="38" class="cap" text-anchor="middle">trainable</text><text x="180" y="38" class="cap acc" text-anchor="middle">data in</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------- D3: why slope matters ----------------
def d_slope():
    s = ['<svg viewBox="0 0 660 250" role="img" aria-label="The same measurement noise on a pixel gives a small error in x where g is steep and a large error where g is flat.">']
    for k, (title, steep) in enumerate([("steep g: small error", True), ("flat g: large error", False)]):
        ox = 30 + k * 330
        s.append(f'<line x1="{ox}" y1="200" x2="{ox+280}" y2="200" class="axis"/><line x1="{ox}" y1="200" x2="{ox}" y2="30" class="axis"/>')
        s.append(f'<text x="{ox+140}" y="240" class="cap" text-anchor="middle">{title}</text><text x="{ox+284}" y="214" class="cap" text-anchor="end">x</text><text x="{ox+6}" y="40" class="cap">pixel</text>')
        if steep:
            s.append(f'<line x1="{ox+40}" y1="190" x2="{ox+260}" y2="40" class="curve"/>')
            yc, xc, half = 115, ox + 150, 15 / (150 / 220)
        else:
            pts = [(ox + 40 + t * 220, 190 - 150 * (t ** 3)) for t in np.linspace(0, 1, 60)]
            s.append(poly(pts, "curve"))
            t0 = 0.5; yc = 190 - 150 * t0 ** 3; xc = ox + 40 + t0 * 220
            slope = 150 * 3 * t0 ** 2 / 220; half = 15 / slope
        s.append(f'<rect x="{ox}" y="{yc-15}" width="{xc-ox}" height="30" class="band"/>')
        s.append(f'<rect x="{xc-half}" y="{yc-15}" width="{2*half}" height="{200-yc+15}" class="band-acc"/>')
        s.append(f'<line x1="{xc-half}" y1="206" x2="{xc+half}" y2="206" class="ln-acc"/><text x="{xc}" y="224" class="cap acc" text-anchor="middle">error in x</text>')
        s.append(f'<text x="{ox+8}" y="{yc+4}" class="cap">± noise</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------- D4: the catch (ramp must come back) ----------------
def d_catch():
    W, H = 640, 250
    X = axis_map(0, 2 * PI, 50, 610); Y = axis_map(-1, 1, 210, 40)
    s = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="The ideal ramp rises from minus one to one over the data range, but a circuit output repeats every 2 pi, so it must come back down, creating sharp corners at 0 and pi.">']
    s.append(f'<rect x="{X(0)}" y="30" width="{X(PI)-X(0)}" height="190" class="shade"/>')
    s.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(2*PI)}" y2="{Y(0)}" class="axis"/>')
    for v, l in [(1, "+1"), (-1, "−1")]:
        s.append(f'<line x1="{X(0)}" y1="{Y(v)}" x2="{X(2*PI)}" y2="{Y(v)}" class="grid"/><text x="{X(0)-8}" y="{Y(v)+4}" class="cap" text-anchor="end">{l}</text>')
    s.append(poly([(X(0), Y(-1)), (X(PI), Y(1))], "curve-cl"))
    s.append(poly([(X(PI), Y(1)), (X(2 * PI), Y(-1))], "curve-cl", 'stroke-dasharray="6 5"'))
    for cx, cy in [(X(PI), Y(1)), (X(0), Y(-1)), (X(2 * PI), Y(-1))]:
        s.append(f'<circle cx="{cx}" cy="{cy}" r="13" class="ring"/>')
    for v, l in [(0, "0"), (PI, "π"), (2 * PI, "2π")]:
        s.append(f'<text x="{X(v)}" y="238" class="cap" text-anchor="middle">{l}</text>')
    s.append(f'<text x="{X(PI/2)}" y="26" class="cap" text-anchor="middle">data range: slope 2/π (the classical best)</text>')
    s.append(f'<text x="{X(3*PI/2)}" y="26" class="cap" text-anchor="middle">free region: must return, anything in [−1, 1]</text>')
    s.append(f'<text x="{X(PI)+20}" y="{Y(1)+30}" class="cap acc">sharp corner</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------- D5: n = 1 is flat at the ends ----------------
def d_n1():
    X = axis_map(0, PI, 50, 330); Y = axis_map(-1, 1, 190, 30)
    s = ['<svg viewBox="0 0 380 230" role="img" aria-label="With one repetition the best shape is a cosine, which is flat at both ends of the data range, so its slope there is zero.">']
    s.append(f'<line x1="{X(0)}" y1="{Y(0)}" x2="{X(PI)}" y2="{Y(0)}" class="axis"/>')
    xs = np.linspace(0, PI, 80)
    s.append(poly([(X(t), Y(-math.cos(t))) for t in xs], "curve"))
    for t in (0, PI):
        y = Y(-math.cos(t))
        s.append(f'<line x1="{X(t)-34}" y1="{y}" x2="{X(t)+34}" y2="{y}" class="ln-acc"/><circle cx="{X(t)}" cy="{y}" r="4" class="dot-acc"/>')
    s.append(f'<text x="{X(0)+40}" y="{Y(-1)+4}" class="cap acc">slope 0</text><text x="{X(PI)-40}" y="{Y(1)+16}" class="cap acc" text-anchor="end">slope 0</text>')
    s.append(f'<text x="{X(0)}" y="214" class="cap" text-anchor="middle">0</text><text x="{X(PI)}" y="214" class="cap" text-anchor="middle">π</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------- D6: experiment loop ----------------
def d_loop():
    s = ['<svg viewBox="0 0 700 220" role="img" aria-label="The solver repeats four steps: solve the problem on a finite set of check points, evaluate the answer everywhere, add the worst points to the set, and stop when the upper and lower bounds agree.">',
         '<defs><marker id="ar2" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" class="fill-ink"/></marker></defs>']
    boxes = [(20, "Solve on check points", "pick the n coefficients"), (190, "Check everywhere", "find worst slope and peak"),
             (360, "Add worst points", "they become new checks"), (530, "Bounds agree?", "upper − lower < 10⁻⁹")]
    for x, t1, t2 in boxes:
        cls = "box-acc" if x == 530 else "box"
        s.append(f'<rect x="{x}" y="50" width="150" height="70" rx="6" class="{cls}"/><text x="{x+75}" y="80" class="t-s" text-anchor="middle">{t1}</text><text x="{x+75}" y="102" class="cap" text-anchor="middle">{t2}</text>')
    for x in (170, 340, 510):
        s.append(f'<line x1="{x}" y1="85" x2="{x+18}" y2="85" class="ln" marker-end="url(#ar2)"/>')
    s.append('<path d="M605,120 L605,170 L95,170 L95,124" class="ln" marker-end="url(#ar2)"/><text x="350" y="190" class="cap" text-anchor="middle">no: repeat</text>')
    s.append('<line x1="605" y1="50" x2="605" y2="22" class="ln-acc" marker-end="url(#ar2)"/><text x="590" y="18" class="cap acc" text-anchor="end">yes: μₙ is pinned to ~7 digits</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------- C1: how close to classical ----------------
def c_ratio():
    pts = [(1, 0), (2, 71.34), (3, 81.22), (4, 81.45), (5, 86.63), (6, 90.31), (7, 90.39), (8, 91.97), (16, 96.29),
           (32, 98.24), (64, 99.18), (128, 99.62), (256, 99.82)]
    X = axis_map(0, 8, 60, 640); Y = axis_map(0, 100, 230, 30)
    s = ['<svg viewBox="0 0 680 270" role="img" aria-label="Best invertibility as a percent of the classical optimum: 0 percent at one repetition, 71 percent at two, 92 percent at eight, 99.8 percent at 256.">']
    for v in (0, 25, 50, 75, 100):
        s.append(f'<line x1="60" y1="{Y(v)}" x2="640" y2="{Y(v)}" class="grid"/><text x="52" y="{Y(v)+4}" class="cap" text-anchor="end">{v}%</text>')
    s.append(f'<line x1="60" y1="{Y(100)}" x2="640" y2="{Y(100)}" class="ln-cl"/><text x="636" y="{Y(100)-8}" class="cap" text-anchor="end">classical ramp = 100%</text>')
    s.append(poly([(X(math.log2(n)), Y(v)) for n, v in pts], "curve"))
    for n, v in pts:
        s.append(f'<circle cx="{X(math.log2(n))}" cy="{Y(v)}" r="4.5" class="dot"><title>n = {n}: {v:.2f}%</title></circle>')
    for n in (1, 2, 4, 8, 16, 32, 64, 128, 256):
        s.append(f'<text x="{X(math.log2(n))}" y="252" class="cap" text-anchor="middle">{n}</text>')
    for n, v, dy in [(2, 71.34, 18), (8, 91.97, 18), (256, 99.82, 18)]:
        s.append(f'<text x="{X(math.log2(n))+8}" y="{Y(v)+dy}" class="t-s">{v:.1f}%</text>')
    s.append(f'<text x="{X(0)+8}" y="{Y(0)-10}" class="t-s">0%</text>')
    s.append('<text x="350" y="268" class="cap" text-anchor="middle">number of data gates n (doubling each step)</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------- C2: held-out test ----------------
def c_heldout():
    nd = {8: .408884, 16: .378045, 20: .380905, 24: .359677, 28: .354767, 32: .358021, 40: .346973, 48: .337572, 56: .337874,
          64: .332312, 72: .324787, 80: .3223, 96: .319399, 112: .311607, 128: .308397, 160: .30204, 256: .288112}
    pA, pC = D["pA"], D["pC"]
    X = axis_map(3, 8.2, 60, 640); Y = axis_map(0.27, 0.42, 240, 30)
    s = ['<svg viewBox="0 0 680 285" role="img" aria-label="The scaled gap n times delta keeps falling. A curve that levels off, meaning a gap of order 1 over n, predicted 0.299 at n equals 256; a curve that keeps falling predicted 0.288; the computed value was 0.288.">']
    for v in (0.28, 0.32, 0.36, 0.40):
        s.append(f'<line x1="60" y1="{Y(v)}" x2="640" y2="{Y(v)}" class="grid"/><text x="52" y="{Y(v)+4}" class="cap" text-anchor="end">{v:.2f}</text>')
    ns = np.geomspace(12, 290, 80)
    s.append(poly([(X(math.log2(n)), Y(pA[0] + pA[1] / math.log(n))) for n in ns], "curve-cl", 'stroke-dasharray="7 5"'))
    s.append(poly([(X(math.log2(n)), Y(pC[0] * n ** -pC[1])) for n in ns], "curve-acc"))
    for n, v in nd.items():
        if n == 256: continue
        s.append(f'<circle cx="{X(math.log2(n))}" cy="{Y(v)}" r="4" class="dot"><title>n = {n}: {v:.4f}</title></circle>')
    xh = X(8)
    s.append(f'<rect x="{xh-7}" y="{Y(.288112)-7}" width="14" height="14" class="hold"><title>n = 256 (held out): 0.2881</title></rect>')
    s.append(f'<text x="{xh-12}" y="{Y(pA[0]+pA[1]/math.log(256))-10}" class="cap" text-anchor="end">“levels off” predicted 0.299</text>')
    s.append(f'<text x="{xh-12}" y="{Y(.2881)+20}" class="cap acc" text-anchor="end">“keeps falling” predicted 0.288 · computed 0.288</text>')
    for n in (8, 16, 32, 64, 128, 256):
        s.append(f'<text x="{X(math.log2(n))}" y="262" class="cap" text-anchor="middle">{n}</text>')
    s.append('<text x="350" y="282" class="cap" text-anchor="middle">n (curves fitted only on n ≤ 160; the square at 256 was kept hidden)</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------- C3: optimal shapes ----------------
def c_shapes():
    X = axis_map(0, 2 * PI, 50, 640); Y = axis_map(-1.05, 1.05, 220, 30)
    s = ['<svg viewBox="0 0 680 255" role="img" aria-label="The best shapes: with two gates the curve is a gentle S; with 32 gates it follows the ideal ramp closely on the data range, then swings between plus one and minus one many times in the free region.">']
    s.append(f'<rect x="{X(0)}" y="26" width="{X(PI)-X(0)}" height="198" class="shade"/>')
    for v in (-1, 0, 1):
        s.append(f'<line x1="{X(0)}" y1="{Y(v)}" x2="{X(2*PI)}" y2="{Y(v)}" class="grid"/><text x="{X(0)-8}" y="{Y(v)+4}" class="cap" text-anchor="end">{v:+d}</text>'.replace("+0", "0"))
    s.append(poly([(X(a), Y(b)) for a, b in D["g32"]], "curve-acc thin"))
    s.append(poly([(X(a), Y(b)) for a, b in D["g2"]], "curve"))
    for v, l in [(0, "0"), (PI, "π"), (2 * PI, "2π")]:
        s.append(f'<text x="{X(v)}" y="242" class="cap" text-anchor="middle">{l}</text>')
    s.append(f'<text x="{X(PI/2)}" y="20" class="cap" text-anchor="middle">data range</text><text x="{X(3*PI/2)}" y="20" class="cap" text-anchor="middle">free region</text>')
    s.append("</svg>")
    return "".join(s)


# ---------------- C4: proven corridor (log-log, real numbers) ----------------
def c_corridor():
    nd = {8: .408884, 16: .378045, 32: .358021, 64: .332312, 128: .308397, 160: .30204, 256: .288112}
    small = {2: .182453, 3: .119539, 4: .118075, 5: .085100, 6: .061659, 7: .061171}
    jack = {8: .18931, 16: .12928, 32: .08139, 64: .04836, 128: .02753, 256: .01539, 512: .00864}
    X = axis_map(1, 9, 70, 640); Y = axis_map(-7, -0.5, 240, 30)   # log2 n, log10 delta
    s = ['<svg viewBox="0 0 680 280" role="img" aria-label="On a log-log plot the computed gap sits between the proven ceiling from an explicit construction and the proven floor that falls like 1 over n squared.">']
    for e in range(-7, 0):
        s.append(f'<line x1="70" y1="{Y(e)}" x2="640" y2="{Y(e)}" class="grid"/><text x="62" y="{Y(e)+4}" class="cap" text-anchor="end">10^{e}</text>')
    ns = np.geomspace(2, 512, 60)
    mu2 = 0.4541667
    s.append(poly([(X(math.log2(n)), Y(math.log10(mu2**2 / (PI * n * n)))) for n in ns], "curve-cl", 'stroke-dasharray="7 5"'))
    s.append(poly([(X(math.log2(n)), Y(math.log10(v))) for n, v in sorted(jack.items())], "curve-cl"))
    data = sorted(list(small.items()) + [(n, v / n) for n, v in nd.items()])
    s.append(poly([(X(math.log2(n)), Y(math.log10(v))) for n, v in data], "curve-acc"))
    s.append(f'<text x="{X(9)-4}" y="{Y(math.log10(jack[512]))-10}" class="cap" text-anchor="end">proven ceiling (explicit construction)</text>')
    s.append(f'<text x="{X(8.2)}" y="{Y(math.log10(.288112/256))+20}" class="cap acc" text-anchor="end">computed optimum</text>')
    s.append(f'<text x="{X(5.5)}" y="{Y(math.log10(mu2**2/(PI*45**2)))+22}" class="cap" text-anchor="middle">proven floor ∝ 1/n²</text>')
    for n in (2, 8, 32, 128, 512):
        s.append(f'<text x="{X(math.log2(n))}" y="260" class="cap" text-anchor="middle">{n}</text>')
    s.append('<text x="355" y="278" class="cap" text-anchor="middle">n · vertical axis: gap δₙ = 2/π − μₙ</text>')
    s.append("</svg>")
    return "".join(s)


def fig(svg, cap):
    return f'<figure><div class="svgwrap">{svg}</div><figcaption>{cap}</figcaption></figure>'


html = f"""<title>Invertible Re-uploading Encodings</title>
<meta name="claude:viewport-fit-sides" content="cover">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="stylesheet" href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@500;600&family=IBM+Plex+Sans:wght@400;500;600&family=IBM+Plex+Mono:wght@400;500&display=swap">
<style>
/* Layout: one reading column; each step = short text + one figure; status chips mark proved vs conjecture */
:root {{
  --bg: #f5f7fa; --surface: #ffffff; --ink: #18202b; --muted: #5a6573; --line: #d5dbe3;
  --accent: #1d63c9; --accent-soft: rgba(29,99,201,0.12); --classic: #c2561f; --classic-soft: rgba(194,86,31,0.10);
  --proved: #1f7a4a; --conj: #9a6a00;
  --f-display: "Space Grotesk", "Segoe UI", system-ui, sans-serif;
  --f-body: "IBM Plex Sans", "Segoe UI", system-ui, sans-serif;
  --f-mono: "IBM Plex Mono", ui-monospace, Menlo, monospace;
}}
@media (prefers-color-scheme: dark) {{ :root:not([data-theme="light"]) {{
  --bg: #11151b; --surface: #181e26; --ink: #e6ebf1; --muted: #9aa6b4; --line: #2c3541;
  --accent: #5b9cf0; --accent-soft: rgba(91,156,240,0.16); --classic: #ea8a55; --classic-soft: rgba(234,138,85,0.12);
  --proved: #5cc48e; --conj: #e0b24a; color-scheme: dark; }} }}
:root[data-theme="dark"] {{
  --bg: #11151b; --surface: #181e26; --ink: #e6ebf1; --muted: #9aa6b4; --line: #2c3541;
  --accent: #5b9cf0; --accent-soft: rgba(91,156,240,0.16); --classic: #ea8a55; --classic-soft: rgba(234,138,85,0.12);
  --proved: #5cc48e; --conj: #e0b24a; color-scheme: dark; }}
body {{ background: var(--bg); color: var(--ink); font-family: var(--f-body); font-size: 16px; line-height: 1.6; }}
main {{ max-width: 760px; margin: 0 auto; padding-block: 40px 64px;
  padding-left: max(16px, env(safe-area-inset-left, 0px)); padding-right: max(16px, env(safe-area-inset-right, 0px));
  display: flex; flex-direction: column; gap: 44px; }}
header {{ display: flex; flex-direction: column; gap: 12px; }}
.eyebrow {{ font-family: var(--f-mono); font-size: 12px; letter-spacing: .08em; text-transform: uppercase; color: var(--muted); }}
h1 {{ font-family: var(--f-display); font-weight: 600; font-size: clamp(28px, 5vw, 40px); line-height: 1.15; margin: 0; text-wrap: balance; }}
h2 {{ font-family: var(--f-display); font-weight: 600; font-size: 22px; line-height: 1.3; margin: 0; text-wrap: balance; display: flex; gap: 12px; align-items: baseline; }}
h2 .step {{ font-family: var(--f-mono); font-size: 13px; color: var(--accent); font-weight: 500; }}
section {{ display: flex; flex-direction: column; gap: 14px; }}
p {{ margin: 0; max-width: 65ch; }}
.lede {{ font-size: 18px; color: var(--muted); max-width: 60ch; }}
.m {{ font-family: var(--f-mono); font-size: 0.92em; }}
figure {{ margin: 4px 0 0; background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 16px; display: flex; flex-direction: column; gap: 10px; }}
.svgwrap {{ overflow-x: auto; }}
.svgwrap svg {{ display: block; width: 100%; min-width: 520px; max-width: 100%; height: auto; }}
figcaption {{ font-size: 14px; color: var(--muted); }}
.key {{ border-left: 3px solid var(--accent); padding: 4px 0 4px 14px; font-weight: 500; }}
.grid2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; align-items: start; }}
.grid2 > * {{ min-width: 0; }}
@media (max-width: 640px) {{ .grid2 {{ grid-template-columns: 1fr; }} }}
.status {{ display: grid; grid-template-columns: auto 1fr; gap: 10px 14px; align-items: baseline; background: var(--surface); border: 1px solid var(--line); border-radius: 8px; padding: 18px; }}
.chip {{ font-family: var(--f-mono); font-size: 11px; letter-spacing: .06em; text-transform: uppercase; padding: 2px 8px; border-radius: 999px; white-space: nowrap; justify-self: start; }}
.chip.proved {{ color: var(--proved); border: 1px solid var(--proved); }}
.chip.num {{ color: var(--accent); border: 1px solid var(--accent); }}
.chip.der {{ color: var(--muted); border: 1px solid var(--muted); }}
.chip.conj {{ color: var(--conj); border: 1px solid var(--conj); }}
ol.open {{ margin: 0; padding-left: 22px; display: flex; flex-direction: column; gap: 6px; max-width: 65ch; }}
/* SVG classes */
svg text {{ font-family: var(--f-body); fill: var(--ink); }}
.t {{ font-size: 15px; font-family: var(--f-mono) !important; }}
.t-s {{ font-size: 13px; font-weight: 500; }}
.cap {{ font-size: 12px; fill: var(--muted) !important; }}
.cap.acc, .acc {{ fill: var(--accent) !important; }}
.box {{ fill: var(--surface); stroke: var(--ink); stroke-width: 1.2; }}
.box-acc {{ fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.5; }}
.cell {{ fill: var(--accent); stroke: var(--surface); stroke-width: 2; }}
.cell-hl {{ fill: var(--accent); stroke: var(--ink); stroke-width: 2.5; fill-opacity: 1 !important; }}
.gate {{ fill: var(--surface); stroke: var(--ink); stroke-width: 1.4; }}
.gate-acc {{ fill: var(--accent-soft); stroke: var(--accent); stroke-width: 1.6; }}
.wire, .ln {{ stroke: var(--ink); stroke-width: 1.4; fill: none; }}
.ln-acc {{ stroke: var(--accent); stroke-width: 2; fill: none; }}
.ln-cl {{ stroke: var(--classic); stroke-width: 1.5; stroke-dasharray: 5 4; fill: none; }}
.fill-ink {{ fill: var(--ink); }}
.axis {{ stroke: var(--muted); stroke-width: 1; }}
.grid {{ stroke: var(--line); stroke-width: 1; }}
.curve {{ stroke: var(--accent); stroke-width: 2.4; fill: none; stroke-linejoin: round; }}
.curve-acc {{ stroke: var(--accent); stroke-width: 2.4; fill: none; stroke-linejoin: round; }}
.curve-acc.thin {{ stroke-width: 1.3; opacity: .8; stroke: var(--classic); }}
.curve-cl {{ stroke: var(--classic); stroke-width: 2; fill: none; }}
.dot {{ fill: var(--accent); stroke: var(--surface); stroke-width: 2; }}
.dot-acc {{ fill: var(--accent); }}
.hold {{ fill: var(--surface); stroke: var(--accent); stroke-width: 2.5; }}
.band {{ fill: var(--classic-soft); }}
.band-acc {{ fill: var(--accent-soft); }}
.shade {{ fill: var(--accent-soft); opacity: .55; }}
.ring {{ fill: none; stroke: var(--classic); stroke-width: 2; }}
.legend {{ display: flex; flex-wrap: wrap; gap: 6px 18px; font-size: 13px; color: var(--muted); }}
.legend span::before {{ content: ""; display: inline-block; width: 18px; height: 3px; vertical-align: middle; margin-right: 6px; background: currentColor; }}
.legend .a {{ color: var(--accent); }} .legend .c {{ color: var(--classic); }}
</style>
<main>
<header>
  <div class="eyebrow">Paper explainer · draft v0</div>
  <h1>How well can a tiny quantum circuit encode a number so it can be read back?</h1>
  <p class="lede">A walk through the idea and the experiments of our draft, in seven steps, with no prior quantum knowledge assumed.</p>
</header>

<section>
  <h2><span class="step">Step 1</span>Turning numbers into an image</h2>
  <p>We start from a list of numbers <span class="m">a₁ … a_d</span>, each between 0 and π/2. For every pair of numbers we make one pixel, whose value is <span class="m">g(aᵢ + aⱼ)</span>. So the pixel only depends on the <em>sum</em> of the two numbers, and that sum always lands between 0 and π. This is called a Gram encoding. A well-known classical version, the Gramian Angular Field, uses <span class="m">g = cos</span> to turn time series into pictures.</p>
  {fig(d_encoding(), "Each pixel stores one sum. The function g decides how the sum becomes a brightness.")}
</section>

<section>
  <h2><span class="step">Step 2</span>Where g comes from: a one-qubit circuit</h2>
  <p>In the quantum-inspired version, g is what you measure from a single qubit. The data enters through a gate <span class="m">S(x)</span> that is repeated <span class="m">n</span> times, with adjustable gates <span class="m">W</span> in between. A known result says the output is always a smooth wave made of frequencies 1 to n (a Fourier series), and that it never leaves the range −1 to +1, for any x, not only on the data.</p>
  <p class="key">Using known results, we showed the converse too: every such wave can be built with n data gates. So "what can the circuit do?" becomes a clean math question about waves.</p>
  {fig(d_circuit(), "More repetitions n means higher frequencies are allowed, so g can have sharper features.")}
</section>

<section>
  <h2><span class="step">Step 3</span>Why we care about the slope</h2>
  <p>To read a sum back from a pixel, you invert g. Measurements are noisy, so each pixel is off by a little. Where g is steep, that small error barely moves the answer. Where g is flat, the same error spreads into a large range of possible sums. So the quality score is the <strong>smallest slope</strong> of g over the data range, written <span class="m">μ</span>. Bigger is better, and μ = 0 means some sums can't be recovered reliably.</p>
  {fig(d_slope(), "Same pixel noise (horizontal band) in both panels. The blue bracket is the resulting uncertainty in the sum.")}
</section>

<section>
  <h2><span class="step">Step 4</span>The best possible shape, and the catch</h2>
  <p>If g only has to stay between −1 and +1, the best you can do is a straight ramp from −1 to +1 across the data range. Its slope is <span class="m">2/π ≈ 0.637</span>. That is the classical benchmark. The catch is that a circuit output is a wave. It repeats every 2π, so after climbing it has to come back down. The ideal shape then has sharp corners, and a wave built from frequencies up to n cannot turn a sharp corner.</p>
  {fig(d_catch(), "The rounding at the corners is where invertibility is lost. Outside the data range the wave is free to do anything between −1 and +1.")}
  <div class="grid2">
    {fig(d_n1(), "With one data gate the only waves are shifted cosines, and every cosine is flat somewhere in a range this long.")}
    <div style="display:flex;flex-direction:column;gap:10px">
      <p><strong>One gate is useless (proved).</strong> With n = 1, every possible g has slope zero somewhere on the data range, so μ = 0. The classical Gramian Angular Field has the same problem: cos is flat at both ends.</p>
      <p><strong>Two gates reach 71% (proved).</strong> We found the exact best shape for n = 2. Its slope is <span class="m">μ₂ ≈ 0.454</span>, which is 71.3% of the classical 2/π. We also have a short certificate showing nothing does better.</p>
    </div>
  </div>
</section>

<section>
  <h2><span class="step">Step 5</span>The experiment: a computer search for the best wave</h2>
  <p>For larger n there is no formula, so we compute the answer. The unknowns are the n numbers that set the wave's shape. We ask: make the smallest slope on the data range as big as possible, while keeping the wave inside [−1, 1] everywhere. This is a linear program, the standard kind of optimisation problem. The solver can only check finitely many points, so it repeatedly finds where the current answer is worst and adds those points as new checks. It gives an upper and a lower bound on the true best value, and stops when they agree to about 7 digits.</p>
  {fig(d_loop(), "The cutting-plane loop we used, up to n = 256. Each answer comes with a guaranteed bracket, not just an estimate.")}
</section>

<section>
  <h2><span class="step">Step 6</span>What we found</h2>
  <p>More gates help, fast at first and then slowly. The gap to the classical benchmark shrinks toward zero but never reaches it.</p>
  {fig(c_ratio(), "Best invertibility as a percent of the classical ramp. Hover a point for its exact value.")}
  <p>The real question is how fast the gap <span class="m">δₙ = 2/π − μₙ</span> closes. The natural guess is "like 1/n". If so, <span class="m">n × δₙ</span> would level off at a constant. It doesn't: it keeps falling. To test this fairly, we fitted both kinds of curve on n ≤ 160 and predicted the value at n = 256 before computing it.</p>
  {fig(c_heldout(), "Dashed orange: a curve that levels off (gap like 1/n). Solid blue: a curve that keeps falling (gap shrinking faster than 1/n). The hidden point at n = 256 matched the falling curve.")}
  <div class="legend"><span class="c">levels off (gap ∝ 1/n)</span><span class="a">keeps falling (gap shrinks faster)</span></div>
  <p>We also looked at the best shapes themselves. They hug the ideal ramp on the data range, then use the free region in a surprising way: they swing all the way between +1 and −1, many times.</p>
  {fig(c_shapes(), "Blue: the exact best shape with 2 gates. Orange: the best shape with 32 gates. The shaded band is the data range.")}
  <div class="legend"><span class="a">n = 2 (exact)</span><span class="c">n = 32 (computed)</span></div>
</section>

<section>
  <h2><span class="step">Step 7</span>What is proved, and what is still a guess</h2>
  <p>We proved a floor and a ceiling for the gap. The floor falls like 1/n², the ceiling a bit slower than 1/n. The computed values sit between them, much closer to the ceiling. Narrowing this corridor is the main open problem.</p>
  {fig(c_corridor(), "Log-log plot with real numbers. Dashed: proven floor. Solid orange: proven ceiling from an explicit construction. Blue: the computed optimum.")}
  <div class="status" role="list">
    <span class="chip proved">proved</span><span>One data gate gives μ = 0.</span>
    <span class="chip der">derived</span><span>Every bounded wave of degree n can be built with n data gates (from published lemmas).</span>
    <span class="chip proved">proved</span><span>Two gates: μ₂ ≈ 0.454 exactly (71.3% of classical).</span>
    <span class="chip proved">proved</span><span>The gap is at least about 1/n² and at most about 1/n^(1−ε).</span>
    <span class="chip num">computed</span><span>Exact best values up to n = 256, with 7-digit brackets.</span>
    <span class="chip conj">conjecture</span><span>The gap shrinks faster than 1/n, perhaps like 1/(n log n).</span>
  </div>
</section>

<section>
  <h2>Open questions for our discussion</h2>
  <ol class="open">
    <li>Prove the true speed at which the gap closes. Any floor better than 1/n² would be new.</li>
    <li>Explain why the best shapes swing so hard in the free region. Forbidding the swing changes the gap only a little.</li>
    <li>Build and simulate the actual circuits for n = 2 and n = 3.</li>
    <li>Use the whole image: reading all numbers jointly from the d² pixels may be much more stable than inverting one pixel at a time.</li>
  </ol>
  <p style="color:var(--muted);font-size:14px">Simulation only. No quantum hardware was used, and the paper makes no claim of quantum advantage.</p>
</section>
</main>
"""
open("explainer.html", "w").write(html)
print("ok", len(html))
