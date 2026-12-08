"""Lee el grafico de marea del Comune di Venezia y escribe marea.json.

Uso: python leer_marea.py boletin.jpg marea.json
Las alturas y horas salen de medir la curva azul; el texto impreso, cuando se
lee bien y coincide con la curva, afina el valor. Ante cualquier duda sobre el
formato del grafico termina con error y no escribe nada.
"""
import datetime as dt
import json
import re
import subprocess
import sys
import tempfile

import numpy as np
from PIL import Image

TOPE, FONDO = 200, -75  # cm en los bordes superior e inferior del marco


def exigir(cond, msg):
    if not cond:
        sys.exit("No se publica: " + msg)


def ocr(img, psm, chars=None):
    with tempfile.NamedTemporaryFile(suffix=".png") as f:
        img.save(f.name)
        cmd = ["tesseract", f.name, "-", "--psm", str(psm)]
        if chars:
            cmd += ["-c", "tessedit_char_whitelist=" + chars]
        return subprocess.run(cmd, capture_output=True, text=True).stdout


def ampliar(a, k=4):
    im = Image.fromarray(a.astype("uint8"))
    return im.resize((im.width * k, im.height * k), Image.LANCZOS)


def grupos(idx):
    out = []
    for i in idx:
        if out and i - out[-1][-1] <= 2:
            out[-1].append(i)
        else:
            out.append([i])
    return [float(np.mean(g)) for g in out]


def leer(ruta, ahora):
    a = np.array(Image.open(ruta).convert("RGB")).astype(int)
    H, W, _ = a.shape
    exigir((W, H) == (1024, 480), f"tamano inesperado {W}x{H}")
    gris = a.mean(2)
    azul = (a[..., 2] - a[..., 0] > 90) & (a[..., 2] > 150)

    # Marco y escala
    filas = [y for y in np.where(azul.sum(1) > 600)[0] if 20 < y < H - 20]
    cols = [x for x in np.where(azul[100:400].sum(0) > 200)[0] if 20 < x < W - 8]
    fy, cx = grupos(filas), grupos(cols)
    exigir(len(fy) == 2 and len(cx) == 2, "no se reconoce el marco")
    y0, y1, x0, x1 = fy[0], fy[1], cx[0], cx[1]
    cm = lambda y: TOPE - (y - y0) * (TOPE - FONDO) / (y1 - y0)
    negras = (gris[:, int(x0) + 3:int(x1) - 3] < 90).mean(1)
    cero = grupos([y for y in np.where(negras > 0.7)[0] if y0 + 3 < y < y1 - 3])
    exigir(len(cero) == 1 and abs(cm(cero[0])) < 3, "la escala ha cambiado")

    # Fecha de emision
    titulo = ocr(ampliar(a[5:42], 3), 7)
    m = re.search(r"(\d{1,2})[:.](\d\d)\s+del\s+(\d\d)-(\d\d)-(\d{4})", titulo)
    exigir(m, f"titulo ilegible: {titulo!r}")
    hh, mi, d, me, an = map(int, m.groups())
    emitido = dt.datetime(an, me, d, hh, mi)
    exigir(-dt.timedelta(hours=3) < ahora - emitido < dt.timedelta(hours=36),
           f"boletin atrasado ({emitido})")

    # Medianoches: rayitas grises por encima del marco
    tira = gris[int(y0) - 9:int(y0) - 2]
    med = grupos(np.where((tira > 150).all(0) & (tira < 235).all(0))[0])
    med = [x for x in med if x0 < x < x1]
    exigir(len(med) >= 3, "no se ven las medianoches")
    dia = float(np.mean(np.diff(med)))
    exigir(max(abs(np.diff(med) - dia)) < 2.5, "dias de ancho desigual")
    exigir((med[0] - x0) / dia <= 1.02, "falta la primera medianoche")
    base = dt.datetime(an, me, d) + dt.timedelta(days=1)
    rot = ocr(ampliar(a[int(y0) - 19:int(y0) - 2, int(med[0]) + 3:int(med[0]) + 95]), 7)
    r = re.match(r"\D*(\d{1,2})\s", rot)
    exigir(r and int(r.group(1)) == base.day, f"el primer dia no cuadra: {rot!r}")
    hora = lambda x: base + dt.timedelta(days=(x - med[0]) / dia)

    # Curva azul: centro en cada columna
    xs, ys = [], []
    for x in range(int(x0) + 4, int(x1) - 3):
        col = azul[int(y0) + 3:int(y1) - 2, x]
        if col.any():
            xs.append(x)
            ys.append(np.where(col)[0].mean() + int(y0) + 3)
    exigir(len(xs) > 0.9 * (x1 - x0), "curva incompleta")
    exigir(max(np.diff(xs)) < 12, "huecos en la curva")
    X = np.arange(xs[0], xs[-1] + 1)
    h = cm(np.interp(X, xs, ys))
    suave = np.convolve(np.pad(h, 3, mode="edge"), np.ones(7) / 7, "valid")

    # Maximos y minimos alternos con al menos 3 cm de diferencia
    ext, sentido, i_ext = [], 0, 0
    for i in range(len(suave)):
        dif = suave[i] - suave[i_ext]
        if sentido == 0:
            if abs(dif) > 3:
                sentido, i_ext = (1 if dif > 0 else -1), i
        elif dif * sentido >= 0:
            i_ext = i
        elif -dif * sentido > 3:
            ext.append((i_ext, sentido))
            sentido, i_ext = -sentido, i
    exigir(len(ext) >= 4, "muy pocas mareas detectadas")

    mareas = []
    for i, s in ext:
        v = slice(max(0, i - 10), i + 11)
        p = np.polyfit(X[v] - X[i], h[v], 2)
        exigir(p[0] * s < 0, "extremo dudoso")
        ex = X[i] + float(np.clip(-p[1] / (2 * p[0]), -8, 8))
        alt = float(np.median(h[max(0, i - 2):i + 3]))
        t = hora(ex)
        fondo = np.median(a[int(y0) + 5:int(y0) + 12, int(ex)], axis=0)
        tendencia = bool(fondo.mean() < 225 and np.ptp(fondo) < 6)
        t_txt = h_txt = None
        if not tendencia:
            yc = y0 + (TOPE - alt) * (y1 - y0) / (TOPE - FONDO)
            ya, yb = (yc - 48, yc - 2) if s > 0 else (yc - 4, yc + 40)
            xa, xb = int(ex) - 9, int(ex) + 66
            rec = a[int(ya):int(yb), max(0, xa):min(W, xb)]
            # solo tinta negra: fuera curva, marca de agua y rejilla
            g = np.where(rec.max(2) < 150, rec.mean(2), 255)
            for psm in (6, 11):
                txt = ocr(ampliar(np.pad(g, 8, constant_values=255)), psm)
                for q in re.finditer(r"(\d\d)[:.](\d\d)", txt):
                    H2, M2 = int(q[1]), int(q[2])
                    if H2 < 24 and M2 < 60 and M2 % 5 == 0 and t_txt is None:
                        for dd in (-1, 0, 1):
                            c = dt.datetime(t.year, t.month, t.day, H2, M2) + dt.timedelta(days=dd)
                            if abs(c - t) <= dt.timedelta(minutes=40):
                                t_txt = c
                q = re.search(r"m[a-z]{2}\s*[:.]\s*(-?\d{1,3})\b", txt)
                if q and h_txt is None and abs(int(q[1]) - alt) <= 4:
                    h_txt = int(q[1])
        t5 = dt.datetime(t.year, t.month, t.day) + dt.timedelta(
            minutes=5 * round((t.hour * 60 + t.minute + t.second / 60) / 5))
        mareas.append({
            "t": (t_txt or t5).strftime("%Y-%m-%dT%H:%M"),
            "h": h_txt if h_txt is not None else int(5 * round(alt / 5)),
            "tipo": "max" if s > 0 else "min",
            "hora_aprox": t_txt is None,
            "tendencia": tendencia,
        })
        print(mareas[-1], f"curva: {t:%d %H:%M} {alt:.1f} cm; texto: {t_txt} {h_txt}")
    ts = [m["t"] for m in mareas]
    exigir(ts == sorted(set(ts)), "horas desordenadas")
    return {
        "emitido": emitido.strftime("%Y-%m-%dT%H:%M"),
        "fuente": "Centro Previsioni e Segnalazioni Maree, Comune di Venezia",
        "nota": "Alturas en cm sobre el cero de Punta Salute; horas de Venecia. Lectura automatica del grafico oficial.",
        "mareas": mareas,
    }


if __name__ == "__main__":
    from zoneinfo import ZoneInfo
    ahora = dt.datetime.now(ZoneInfo("Europe/Rome")).replace(tzinfo=None)
    datos = leer(sys.argv[1], ahora)
    with open(sys.argv[2], "w", encoding="utf-8") as f:
        f.write(json.dumps(datos, ensure_ascii=False, indent=1) + "\n")
