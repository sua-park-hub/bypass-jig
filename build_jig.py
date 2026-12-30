# -*- coding: utf-8 -*-
"""bypass V2 지그 3D 모델 (개념 모델).

좌표: 지그 좌표 (u, v) = 유리 쪽(빛이 들어오는 쪽, 위)에서 본 기판 좌표.
      도면(막 쪽에서 본 x, y)과는 u = 25 - x, v = y.
      z = 0 이 기판의 막 면(아래), z = 2.2 가 유리 윗면. 단위 mm.
핀 · aperture · Ag · 투명전극 좌표는 00_현황.md §4-1 발주안 값 그대로.
몸체 · 뚜껑 · PCB 외형과 핀 길이는 Claude가 잡은 값(실제 T4C 몸체 치수 아님).

실행: python build_jig.py  (trimesh, shapely, mapbox_earcut, manifold3d 필요)
"""
import base64, io, json, os
import numpy as np
import trimesh
from shapely.geometry import Polygon, Point, box
from shapely.ops import unary_union

HERE = os.path.dirname(os.path.abspath(__file__))
S = 25.0          # 기판 한 변
T_GLASS = 2.2     # 기판 두께 (2.2 t FTO)
T_AP = 0.2        # aperture 판 두께 (SUS 0.2 t)

# ---- 도면 좌표 (막 쪽에서 본 x, y) : 00_현황.md §4-1 ----
PINS_XY = {'N0': (3.9, 23.2), 'N1': (11.7, 23.2), 'N2': (19.0, 23.2),
           'N3': (23.6, 15.5), 'B': (23.6, 7.1)}
APERT_XY = {'PIN1': (5.0, 14.8), 'PIN2': (12.5, 14.8), 'PIN3': (20.0, 14.8), 'NIP': (20.0, 7.1)}
AG_XY = {
 'N0': [(1.0, 19.6), (6.8, 19.6), (6.8, 24.6), (1.0, 24.6)],
 'N1': [(3.0, 12.6), (7.0, 12.6), (7.0, 17.0), (9.8, 17.0), (9.8, 19.6), (14.6, 19.6),
        (14.6, 24.6), (8.8, 24.6), (8.8, 18.4), (3.0, 18.4)],
 'N2': [(16.3, 0.8), (21.5, 0.8), (21.5, 4.2), (17.1, 4.2), (17.1, 19.6), (21.8, 19.6),
        (21.8, 24.6), (16.3, 24.6), (16.3, 18.4), (10.5, 18.4), (10.5, 12.6), (14.5, 12.6),
        (14.5, 17.0), (16.3, 17.0)],
 'N3': [(23.0, 10.4), (24.7, 10.4), (24.7, 18.4), (18.0, 18.4), (18.0, 12.6), (23.0, 12.6)],
 'B':  [(18.0, 5.1), (24.7, 5.1), (24.7, 9.1), (18.0, 9.1)],
}
TCO_X = [(0.0, 7.6), (8.6, 15.1), (16.1, 22.0)]   # 투명전극 띠 S1, S2, S3

def U(x):            # 막 쪽 x -> 유리 쪽에서 본 u
    return S - x

PINS = {k: (U(x), y) for k, (x, y) in PINS_XY.items()}
APERT = {k: (U(x), y) for k, (x, y) in APERT_XY.items()}

# ---- 지그 외형 (Claude가 잡은 값) ----
B0, B1 = -12.5, 37.5          # 몸체 · 뚜껑 외곽 50 x 50
FLOOR = 6.0                   # 기판 밑 바닥 두께 (핀 길이에 맞춰 조정)
POCKET = 0.1                  # 포켓 한쪽 유격 (전체 0.2)
SCREWS = [(-7.5, -7.5), (32.5, -7.5), (-7.5, 32.5), (32.5, 32.5)]
PCB_T = 1.6
PCB_V0 = -34.5                # PCB는 앞쪽(-v)으로 22 mm 더 나옴: 단자 5개 + 토글
TERM_V = -24.5
TERM_U = {'N0': 32.5, 'N1': 24.0, 'N2': 15.5, 'N3': 7.0, 'B': -8.5}
SW_UV = (-0.5, -24.5)         # BP 토글은 자기가 잇는 두 단자(B, N3) 사이
# PCB 배선 (그림용 경로. 실제 KiCad 배선 아님)
TRACES = {
 'N0': [(21.1, 23.2), (35.0, 23.2), (35.0, -14.0), (32.5, -14.0), (32.5, TERM_V)],
 'N1': [(13.3, 23.2), (13.3, -12.0), (24.0, -12.0), (24.0, TERM_V)],
 'N2': [(6.0, 23.2), (6.0, 19.0), (9.5, 19.0), (9.5, -16.0), (15.5, -16.0), (15.5, TERM_V)],
 'N3': [(1.4, 15.5), (4.0, 15.5), (4.0, -18.0), (7.0, -18.0), (7.0, TERM_V)],
 'B':  [(1.4, 7.1), (-8.5, 7.1), (-8.5, TERM_V)],
 'BP_B':  [(-8.5, TERM_V), (-8.5, -32.0), (-2.0, -32.0), (-2.0, -28.0)],
 'BP_N3': [(7.0, TERM_V), (7.0, -32.0), (1.0, -32.0), (1.0, -28.0)],
}

def circle(u, v, r, n=48):
    return Point(u, v).buffer(r, resolution=n // 4)

def extrude(poly, z0, z1):
    polys = list(poly.geoms) if poly.geom_type == 'MultiPolygon' else [poly]
    out = []
    for p in polys:
        m = trimesh.creation.extrude_polygon(p, z1 - z0)
        m.apply_translation([0, 0, z0])
        out.append(m)
    return out

def union(meshes):
    m = trimesh.boolean.union(meshes, engine='manifold') if len(meshes) > 1 else meshes[0]
    m.merge_vertices()
    return m

def cyl(u, v, r, z0, z1, n=32):
    m = trimesh.creation.cylinder(radius=r, height=z1 - z0, sections=n)
    m.apply_translation([u, v, (z0 + z1) / 2])
    return m

# ---------- 부품 ----------
outer = box(B0, B0, B1, B1)
screw_holes = unary_union([circle(u, v, 1.6) for u, v in SCREWS])
pin_holes = unary_union([circle(u, v, 0.9) for u, v in PINS.values()])
relief = box(2.6, 2.5, 22.4, 19.0)        # 셀 자리는 바닥에 닿지 않게 0.5 파냄
pocket = box(-POCKET, -POCKET, S + POCKET, S + POCKET)
notch = unary_union([circle(-POCKET, 12.5, 5.0), circle(S + POCKET, 12.5, 5.0)])  # 손가락 · 핀셋 자리
TOP = T_GLASS + T_AP                       # 몸체 윗면 = aperture 판 윗면

body = union(
    extrude(outer.difference(screw_holes).difference(pin_holes), -FLOOR, -0.5) +
    extrude(outer.difference(screw_holes).difference(pin_holes).difference(relief), -0.5, 0.0) +
    extrude(outer.difference(screw_holes).difference(pocket).difference(notch), 0.0, TOP))

lid_win = box(2.0, 2.0, 23.0, 23.0)        # 빛 들어오는 창 21 x 21
lid = union(extrude(outer.difference(screw_holes).difference(lid_win), TOP, TOP + 3.0))

chamfer = Polygon([(0, 0), (2.5, 0), (0, 2.5)])   # 방향 표시 모따기 (유리 쪽에서 보면 왼쪽 아래)
ap_holes = unary_union([circle(u, v, 1.5) for u, v in APERT.values()])
aperture = union(extrude(box(0, 0, S, S).difference(chamfer).difference(ap_holes), T_GLASS, TOP))

glass = trimesh.creation.box(extents=[S, S, T_GLASS])
glass.apply_translation([S / 2, S / 2, T_GLASS / 2])

tco = trimesh.util.concatenate(sum([extrude(box(U(x1), 0, U(x0), S), 0.03, 0.06) for x0, x1 in TCO_X], []))
ag = {k: trimesh.util.concatenate(extrude(Polygon([(U(x), y) for x, y in pts]), 0.0, 0.03))
      for k, pts in AG_XY.items()}

def pin_mesh(u, v):
    return trimesh.util.concatenate([cyl(u, v, 0.55, -FLOOR, -0.9), cyl(u, v, 0.30, -0.9, 0.0)])
pin = {k: pin_mesh(u, v) for k, (u, v) in PINS.items()}

pcb_out = box(B0, PCB_V0, B1, B1).difference(screw_holes)
pcb = union(extrude(pcb_out, -FLOOR - PCB_T, -FLOOR))

zt = -FLOOR
# 바인딩 포스트: 금속 받침 + 색 손잡이
post_metal = trimesh.util.concatenate(
    [cyl(u, TERM_V, 3.0, zt, zt + 1.6, 6) for u in TERM_U.values()] +
    [cyl(u, TERM_V, 1.6, zt + 1.6, zt + 12.5) for u in TERM_U.values()])
cap = {k: trimesh.util.concatenate([cyl(u, TERM_V, 3.4, zt + 2.4, zt + 9.0, 40),
                                    cyl(u, TERM_V, 2.6, zt + 9.0, zt + 10.6, 40)])
       for k, u in TERM_U.items()}

sw_box = trimesh.creation.box(extents=[7.0, 12.0, 7.0])
sw_box.apply_translation([SW_UV[0], SW_UV[1], zt + 3.5])
switch = trimesh.util.concatenate([sw_box, cyl(SW_UV[0], SW_UV[1], 2.4, zt + 7.0, zt + 9.0)])
LEVER_PIVOT = [SW_UV[0], SW_UV[1], zt + 8.0]
lever = trimesh.util.concatenate([cyl(0, 0, 1.1, 0.0, 8.5, 24), cyl(0, 0, 1.5, 6.5, 9.5, 24)])  # 원점 = 회전축

screws = trimesh.util.concatenate([cyl(u, v, 2.75, TOP + 3.0, TOP + 5.5) for u, v in SCREWS])
tape = cyl(APERT['PIN3'][0], APERT['PIN3'][1], 2.4, TOP, TOP + 0.12, 40)   # 가림 시험용 검은 테이프

PARTS = {'pcb': pcb, 'post_metal': post_metal, 'switch': switch, 'lever': lever, 'body': body,
         'tco': tco, 'glass': glass, 'aperture': aperture, 'tape': tape, 'lid': lid, 'screws': screws}
for k in PINS:
    PARTS['pin_' + k] = pin[k]; PARTS['ag_' + k] = ag[k]; PARTS['cap_' + k] = cap[k]

# ---------- 점검 ----------
for k in ('body', 'lid', 'aperture', 'pcb'):
    m = PARTS[k]
    print(f'{k:9s} watertight={m.is_watertight} volume={m.volume:9.1f} mm3 bounds={np.round(m.bounds, 2).tolist()}')
for k, (u, v) in PINS.items():
    x = S - u
    inside = Polygon(AG_XY[k]).contains(Point(x, v))
    edge = Polygon(AG_XY[k]).exterior.distance(Point(x, v))
    print(f'pin {k}: u={u:5.1f} v={v:5.1f}  Ag 조각 안={inside}  Ag 가장자리까지 {edge:.2f}  바닥 relief 밖={not relief.contains(Point(u, v))}')
for k, (u, v) in APERT.items():
    print(f'aperture {k}: u={u:5.1f} v={v:5.1f}  뚜껑 창 안={lid_win.contains(circle(u, v, 1.5))}')

# ---------- 저장 ----------
lever_asm = lever.copy(); lever_asm.apply_translation(LEVER_PIVOT)
STL_OUT = {'bypass_jig_body.stl': body, 'bypass_jig_lid.stl': lid,
           'bypass_jig_aperture_plate.stl': aperture, 'bypass_jig_pcb_outline.stl': pcb,
           'bypass_jig_assembly.stl': trimesh.util.concatenate(
               [PARTS[k] for k in PARTS if k not in ('tape', 'lever', 'tco') and not k.startswith('ag_')] + [lever_asm])}
for name, m in STL_OUT.items():
    m.export(os.path.join(HERE, name))

def b64(m):
    buf = io.BytesIO(); m.export(buf, file_type='stl'); return base64.b64encode(buf.getvalue()).decode()

data = {k: b64(m) for k, m in PARTS.items()}
labels = {'pins': {k: [u, v] for k, (u, v) in PINS.items()},
          'cells': {k: [u, v] for k, (u, v) in APERT.items()},
          'terms': {k: [u, TERM_V] for k, u in TERM_U.items()},
          'sw': list(SW_UV), 'pivot': LEVER_PIVOT, 'top': TOP, 'floor': FLOOR, 'traces': TRACES}
with open(os.path.join(HERE, 'viewer_template.html'), encoding='utf-8') as f:
    html = f.read()
html = html.replace('/*DATA*/{}', json.dumps(data)).replace('/*LABELS*/{}', json.dumps(labels))
with open(os.path.join(HERE, 'index.html'), 'w', encoding='utf-8') as f:
    f.write(html)
print('saved', list(STL_OUT), 'index.html', round(len(html) / 1024), 'kB')
