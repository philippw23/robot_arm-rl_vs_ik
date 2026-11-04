# Übung 1: Body-Baum des UR5e (bei q = 0)

Quelle: [`assets/universal_robots_ur5e/ur5e.xml`](../assets/universal_robots_ur5e/ur5e.xml)

Regeln:
- Nur `pos`/`quat` von `<body>` und `<site>` verwenden, **nicht** von `<inertial>` oder `<geom>`.
- Kein `pos` → (0, 0, 0). Kein `quat` → keine Drehung. Kein `axis` am `<joint>` → Default **y**.
- Zeilen 0–2 sind als Beispiel ausgefüllt.

---

## Tabelle A: Werte aus der XML

| # | Body | Eltern-Body | `pos` (im Eltern-Frame) | `quat` | Rotation in Worten | Gelenk | Gelenkachse (lokal) |
|---|---|---|---|---|---|---|---|
| 0 | base | world | (0, 0, 0) | 0 0 0 -1 | 180° um z | — | — |
| 1 | shoulder_link | base | (0, 0, 0.163) | — | keine | shoulder_pan_joint | z |
| 2 | upper_arm_link | shoulder_link | (0, 0.138, 0) | 1 0 1 0 | 90° um y | shoulder_lift_joint | y |
| 3 | forearm_link | upper_arm_link | (0 -0.131 0.425) | - | keine | elbow_joint | y |
| 4 | wrist_1_link | forearm_link | (0 0 0.392) | 1 0 1 0 | 90° um +y | wrist_1_joint | y |
| 5 | wrist_2_link | wrist_1_link | (0 0.127 0) | - | keine | wrist_2_joint | z |
| 6 | wrist_3_link | wrist_2_link | (0 0 0.1) | - | keine | wrist_3_joint | y |
| 7 | attachment_site (Site) | wrist_3_link | (0 0.1 0) | -1 1 0 0 | -90° um +x | — | — |

---

## Tabelle B: Lage in der Welt bei q = 0

Vorgehen pro Zeile (nur die Zeile darüber wird gebraucht):
- **Position** = Weltposition des Eltern-Bodys + `pos`, wobei `pos` entlang der **Achsen des Eltern-Bodys** abgetragen wird.
- **Achsen** = Achsen des Eltern-Bodys, gedreht um `quat` (falls vorhanden).
  Für 90° um y: neue x = alte −z, neue y = alte y, neue z = alte x.

| # | Body | Weltposition (x, y, z) [m] | x-Achse zeigt nach | y-Achse zeigt nach | z-Achse zeigt nach | Gelenkachse in Welt |
|---|---|---|---|---|---|---|
| 0 | base            | (0, 0, 0) | −x | −y | +z | — |
| 1 | shoulder_link   | (0, 0, 0.163) | −x | −y | +z | +z |
| 2 | upper_arm_link  | (0, −0.138, 0.163) | −z | −y | −x | −y |
| 3 | forearm_link    | (−0.425, −0.007, 0.163) | −z | −y | −x | −y |
| 4 | wrist_1_link    | (−0.817, −0.007, 0.163) | +x | −y | −z | −y |
| 5 | wrist_2_link    | (−0.817, −0.134, 0.163) | +x | −y | −z | −z |
| 6 | wrist_3_link    | (−0.817, −0.134, 0.063) | +x | −y | −z | −y |
| 7 | **attachment_site** | **(−0.817, −0.234, 0.063)** | +x | +z | −y | — |

---

## Kontrolle

- [ ] Achsen mit dem Viewer verglichen (pausiert → Reset → Rendering → Frame → Body)
- [x] Endeffektor-Position mit `d.site("attachment_site").xpos` verglichen (Übung 2)

Berechnung von Hand: (−0.817, −0.234, 0.063)
Ergebnis aus MuJoCo:  (−0.817, −0.234, 0.063) ✓ (Achsen ebenfalls identisch)

## Notizen

### Rechenweg Tabelle B

Regel: `p_kind = p_eltern + pos_x·(x-Achse Eltern) + pos_y·(y-Achse Eltern) + pos_z·(z-Achse Eltern)`

**3 forearm_link:** Eltern = upper_arm (x→−z, y→−y, z→−x), `pos` (0, −0.131, 0.425)
- −0.131 · (−y) = +0.131 in y; 0.425 · (−x) = −0.425 in x
- p = (0, −0.138, 0.163) + (−0.425, +0.131, 0) = **(−0.425, −0.007, 0.163)**
- keine Drehung → Achsen wie upper_arm. Gelenkachse lokal y → Welt −y

**4 wrist_1_link:** Eltern = forearm (x→−z, y→−y, z→−x), `pos` (0, 0, 0.392)
- 0.392 · (−x) → p = **(−0.817, −0.007, 0.163)**
- Drehung +90° um y: neue x = alte −z = −(−x) = **+x**, neue y = alte y = **−y**, neue z = alte x = **−z**
- Gelenkachse lokal y → Welt −y

**5 wrist_2_link:** Eltern = wrist_1 (x→+x, y→−y, z→−z), `pos` (0, 0.127, 0)
- 0.127 · (−y) → p = **(−0.817, −0.134, 0.163)**
- keine Drehung. Gelenkachse lokal **z** → Welt **−z**

**6 wrist_3_link:** Eltern = wrist_2, `pos` (0, 0, 0.1)
- 0.1 · (−z) → p = **(−0.817, −0.134, 0.063)**
- keine Drehung. Gelenkachse lokal y → Welt −y

**7 attachment_site:** Eltern = wrist_3 (x→+x, y→−y, z→−z), `pos` (0, 0.1, 0)
- 0.1 · (−y) → p = **(−0.817, −0.234, 0.063)**
- Drehung −90° um x: neue x = alte x = **+x**, neue y = alte −z = **+z**, neue z = alte y = **−y**
- Die z-Achse des Endeffektors (Werkzeugrichtung) zeigt also nach −y, aus dem Flansch heraus.

### Beobachtungen
- Bei q = 0 liegt der Arm waagerecht: Oberarm und Unterarm zeigen entlang −x (0.425 + 0.392 = 0.817).
- Die Achsen von shoulder_lift, elbow und wrist_1 sind alle −y, also **parallel**. Das ist die Besonderheit des UR, die die analytische IK ermöglicht (Phase 3).
- Die y-Versätze −0.138 + 0.131 + … ergeben zusammen den seitlichen Abstand, der im DH-Parameter d4 steckt.

