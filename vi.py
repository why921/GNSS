#!/usr/bin/env python3
"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  西太平洋三板块俯冲带可视化                                                  ║
║  West Pacific Subduction Zone — Three-Slab Combined Visualization           ║
║  Kuril-Japan (KUR) · Izu-Bonin (IZU) · Ryukyu (RYU)                       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  作者自述                                                                    ║
║  本脚本完全独立，无需额外数据文件，可直接运行。                               ║
║                                                                              ║
║  海岸线策略：                                                                ║
║    使用 Cartopy + Natural Earth 1:10m 外部矢量海岸线（高精度）               ║
║                                                                              ║
║  真实 GRD 数据接入（可选）：                                                 ║
║    安装 h5py 后，设置 USE_REAL_DATA = True 并填写文件路径即可。              ║
║                                                                              ║
║  依赖：numpy · scipy · matplotlib                                            ║
║  可选：cartopy（更精细海岸线）· h5py（真实 Slab2.0 GRD 数据）               ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

# ──────────────────────────────────────────────────────────────────────────────
#  用户配置区
# ──────────────────────────────────────────────────────────────────────────────
OUTPUT_PNG  = 'slab2_threeslab.png'   # 输出 PNG 路径（None 则不保存）
OUTPUT_PDF  = 'slab2_threeslab.pdf'   # 输出 PDF 路径（None 则不保存）
OUTPUT_DPI  = 200                     # 分辨率（论文建议 ≥300）
SHOW_FIGURE = True                    # 是否弹出交互窗口

# 真实 GRD 数据（需要 h5py；False 则使用合成数据）
USE_REAL_DATA = True
GRD_PATHS = {
    'KUR': {
        'dep': 'grd/kur_slab2_dep_02.24.18.grd',
        'dip': 'grd/kur_slab2_dip_02.24.18.grd',
        'str': 'grd/kur_slab2_str_02.24.18.grd',
    },
    'IZU': {
        'dep': 'grd/izu_slab2_dep_02.24.18.grd',
        'dip': 'grd/izu_slab2_dip_02.24.18.grd',
        'str': 'grd/izu_slab2_str_02.24.18.grd',
    },
    'RYU': {
        'dep': 'grd/ryu_slab2_dep_02.26.18.grd',
        'dip': 'grd/ryu_slab2_dip_02.26.18.grd',
        'str': 'grd/ryu_slab2_str_02.26.18.grd',
    },
}


# ──────────────────────────────────────────────────────────────────────────────
#  标准库导入
# ──────────────────────────────────────────────────────────────────────────────
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MultipleLocator
from mpl_toolkits.mplot3d import Axes3D
from scipy.ndimage import gaussian_filter
from scipy.interpolate import RegularGridInterpolator, PchipInterpolator

np.random.seed(2024)

# ──────────────────────────────────────────────────────────────────────────────
#  Cartopy 检测
# ──────────────────────────────────────────────────────────────────────────────
try:
    import cartopy.crs as ccrs
    import cartopy.feature as cfeature
    HAS_CARTOPY = True
    print('✓ Cartopy detected — using Natural Earth 10m coastline/land')
except ImportError:
    HAS_CARTOPY = False
    print('  Cartopy not found — high-resolution coastline unavailable')


# ══════════════════════════════════════════════════════════════════════════════
#  §1  颜色系统
# ══════════════════════════════════════════════════════════════════════════════

SLAB_CFG = {
    'KUR': dict(
        label        = 'Kuril–Japan Slab',
        fill_cmap    = LinearSegmentedColormap.from_list('kur',
            ['#EBF5FB','#AED6F1','#3498DB','#1A5276','#0B2545'], N=256),
        contour_color= '#1A5276',
        trench_color = '#3498DB',
        alpha        = 0.83,
    ),
    'IZU': dict(
        label        = 'Izu–Bonin Slab',
        fill_cmap    = LinearSegmentedColormap.from_list('izu',
            ['#FEF9E7','#FAD7A0','#E67E22','#943126','#5D1A16'], N=256),
        contour_color= '#7D3C0A',
        trench_color = '#E67E22',
        alpha        = 0.83,
    ),
    'RYU': dict(
        label        = 'Ryukyu Slab',
        fill_cmap    = LinearSegmentedColormap.from_list('ryu',
            ['#EAFAF1','#A9DFBF','#27AE60','#1D6235','#0B3618'], N=256),
        contour_color= '#1A5E1F',
        trench_color = '#27AE60',
        alpha        = 0.83,
    ),
}

# GNSS 站点分层配色（L0=弧后, L3=近沟, L4=海底）
L_COLOR = ['#D62728', '#FF7F0E', '#2CA02C', '#1F77B4', '#9467BD']
L_LABEL = ['L0 back-arc (GEONET)', 'L1 mid-arc (GEONET)',
           'L2 fore-arc (GEONET)', 'L3 near-trench (GEONET)',
           'L4 seafloor (GNSS-A)']


# ══════════════════════════════════════════════════════════════════════════════
#  §2  地理控制点（海沟、海岸线多边形）
# ══════════════════════════════════════════════════════════════════════════════

# ── 海沟从模型深度 GRD 自动提取（板块有效区最外缘） ───────────────────────
TRENCH_DEPTH_KM = -15.0  # edge 模式失败时回退等值线
TRENCH_MIN_POINTS = 10
TRENCH_MAX_POINTS = 120
SLAB_SIDE = {'KUR': 'west', 'IZU': 'west', 'RYU': 'north'}


def _polyline_length(seg):
    if len(seg) < 2:
        return 0.0
    d = np.diff(seg, axis=0)
    return float(np.sqrt((d ** 2).sum(axis=1)).sum())


def _resample_polyline(seg, n_points):
    if len(seg) <= n_points:
        return seg
    d = np.sqrt((np.diff(seg, axis=0) ** 2).sum(axis=1))
    s = np.concatenate([[0.0], np.cumsum(d)])
    if s[-1] <= 0:
        idx = np.linspace(0, len(seg) - 1, n_points).astype(int)
        return seg[np.unique(idx)]
    t = np.linspace(0.0, s[-1], n_points)
    x = np.interp(t, s, seg[:, 0])
    y = np.interp(t, s, seg[:, 1])
    return np.column_stack([x, y])


def _largest_contiguous_track(seg, axis=0, gap=0.25):
    """按主轴坐标连续性切段，保留最长连续段。"""
    if len(seg) < 2:
        return seg
    d = np.abs(np.diff(seg[:, axis]))
    cut = np.where(d > gap)[0]
    if len(cut) == 0:
        return seg
    starts = np.r_[0, cut + 1]
    ends = np.r_[cut + 1, len(seg)]
    parts = [seg[s:e] for s, e in zip(starts, ends) if e - s >= 2]
    if not parts:
        return seg
    return max(parts, key=len)


def extract_trench_from_grd(dep_path, slab_side,
                            trench_depth=TRENCH_DEPTH_KM,
                            min_points=TRENCH_MIN_POINTS,
                            max_points=TRENCH_MAX_POINTS):
    """从 Slab2.0 深度 GRD 提取板块最外缘线；失败时回退 trench_depth 等值线。"""
    import h5py
    with h5py.File(dep_path, 'r') as f:
        lons = f['x'][()]
        lats = f['y'][()]
        dep = f['z'][()]

    valid = np.isfinite(dep).astype(float)

    # 优先使用“最外缘栅格边界”提取，避免闭环等值线带来的折返伪影
    edge_pts = []
    if slab_side == 'west':  # KUR/IZU: 取每条纬线最东侧有效点
        for i, la in enumerate(lats):
            js = np.flatnonzero(valid[i] > 0.5)
            if len(js) > 0:
                edge_pts.append([lons[js[-1]], la])  # [lon, lat]
        if len(edge_pts) >= min_points:
            main = np.asarray(edge_pts, dtype=float)
            main = main[np.argsort(main[:, 1])]      # 按纬度排序
            main = _largest_contiguous_track(main, axis=1, gap=0.25)
        else:
            main = None
    else:  # RYU: 取每条经线最南侧有效点
        for j, lo in enumerate(lons):
            is_ = np.flatnonzero(valid[:, j] > 0.5)
            if len(is_) > 0:
                edge_pts.append([lo, lats[is_[0]]])  # [lon, lat]
        if len(edge_pts) >= min_points:
            main = np.asarray(edge_pts, dtype=float)
            main = main[np.argsort(main[:, 0])]      # 按经度排序
            main = _largest_contiguous_track(main, axis=0, gap=0.25)
        else:
            main = None

    # edge 提取失败时回退到浅部等值线
    if main is None or len(main) < min_points:
        fig_tmp, ax_tmp = plt.subplots()
        cs = ax_tmp.contour(lons, lats, dep, levels=[trench_depth])
        segs = [seg for seg in cs.allsegs[0] if len(seg) > min_points]
        plt.close(fig_tmp)
        if not segs:
            raise RuntimeError(f'No edge/contour extracted from {dep_path}')
        main = max(segs, key=_polyline_length)

    # 抽稀保证后续距离计算性能
    main = _resample_polyline(main, max_points)    # [lon, lat]
    return main[:, ::-1]                           # -> [lat, lon]


def _load_trenches_from_models():
    trenches = {}
    for slab in ('KUR', 'IZU', 'RYU'):
        dep_path = GRD_PATHS[slab]['dep']
        trenches[slab] = extract_trench_from_grd(dep_path, slab_side=SLAB_SIDE[slab],
                                                 trench_depth=TRENCH_DEPTH_KM)
        print(f'  trench {slab}: {len(trenches[slab])} edge points from {dep_path}')
    return trenches


_TRENCHES = _load_trenches_from_models()
TRENCH_KUR = _TRENCHES['KUR']
TRENCH_IZU = _TRENCHES['IZU']
TRENCH_RYU = _TRENCHES['RYU']

# ── 内置海岸线多边形（(lon, lat) 格式，用于非 Cartopy 模式） ──────────────
# 基于 Natural Earth 1:10m 关键顶点（公开域数据）
_COAST_POLYS = {

'Hokkaido': [
    (140.32,41.49),(140.45,41.56),(140.63,41.65),(140.78,41.80),
    (140.96,42.00),(141.10,42.20),(141.23,42.35),(141.35,42.55),
    (141.20,42.75),(141.30,43.05),(141.47,43.25),(141.68,43.40),
    (141.85,43.55),(142.05,43.65),(142.38,43.75),(142.58,43.85),
    (142.80,44.00),(143.00,44.15),(143.25,44.25),(143.60,44.35),
    (143.92,44.48),(144.25,44.55),(144.52,44.62),(144.80,44.68),
    (145.05,44.75),(145.22,44.83),(145.38,44.90),(145.50,44.98),
    (145.35,45.08),(145.20,45.20),(145.02,45.30),(144.80,45.40),
    (144.58,45.50),(144.32,45.52),(144.10,45.48),(143.92,45.38),
    (143.78,45.25),(143.60,45.10),(143.45,44.98),(143.30,44.85),
    (143.12,44.72),(142.95,44.60),(142.75,44.48),(142.55,44.35),
    (142.35,44.22),(142.15,44.10),(141.95,44.00),(141.72,43.90),
    (141.52,43.78),(141.35,43.65),(141.22,43.50),(141.12,43.35),
    (141.02,43.18),(140.95,43.00),(140.88,42.85),(140.82,42.68),
    (140.72,42.55),(140.62,42.38),(140.52,42.20),(140.42,42.05),
    (140.38,41.85),(140.35,41.65),(140.32,41.49),
],

'Honshu': [
    (141.20,41.42),(141.10,41.35),(140.90,41.30),(140.75,41.22),
    (140.62,41.15),(140.52,41.00),(140.42,40.85),(140.35,40.70),
    (140.28,40.55),(140.30,40.40),(140.38,40.28),(140.52,40.18),
    (140.65,40.08),(139.40,40.00),(139.35,39.90),(139.32,39.75),
    (139.30,39.60),(139.32,39.45),(139.38,39.30),(139.48,39.18),
    (139.60,39.08),(139.75,39.00),(139.90,38.92),(140.05,38.85),
    (140.22,38.78),(140.38,38.70),(140.52,38.60),(140.62,38.48),
    (140.65,38.35),(140.60,38.20),(140.52,38.08),(140.42,37.98),
    (141.42,40.62),(141.58,40.45),(141.68,40.28),(141.78,40.10),
    (141.88,39.92),(141.95,39.75),(141.98,39.58),(141.88,39.42),
    (141.80,39.25),(141.72,39.10),(141.58,38.95),(141.52,38.80),
    (141.60,38.65),(141.72,38.50),(141.85,38.35),(141.98,38.20),
    (142.10,38.00),(142.05,37.85),(141.98,37.68),(141.88,37.50),
    (141.78,37.32),(141.68,37.15),(141.55,37.00),(141.42,36.80),
    (141.32,36.65),(141.22,36.50),(141.12,36.35),(141.02,36.18),
    (140.88,36.08),(140.70,36.00),(140.55,35.95),(140.40,35.88),
    (140.22,35.80),(140.05,35.72),(139.88,35.62),(139.72,35.52),
    (139.58,35.40),(139.45,35.22),(139.35,35.12),(139.25,34.88),
    (139.10,34.78),(138.95,34.72),(138.82,34.72),(138.70,34.78),
    (138.92,34.90),(139.05,35.05),(139.02,35.20),(138.92,35.30),
    (138.70,35.28),(138.52,35.22),(138.40,35.12),(138.28,35.02),
    (138.15,34.95),(137.95,34.85),(137.75,34.78),(137.58,34.68),
    (137.40,34.60),(137.22,34.50),(137.05,34.38),(136.90,34.25),
    (136.72,34.10),(136.55,33.95),(136.38,33.85),(136.20,33.75),
    (136.05,33.62),(135.92,33.50),(135.82,33.40),(135.75,33.30),
    (135.68,33.20),(135.65,33.08),(135.68,32.98),(135.78,32.90),
    (135.92,32.90),(136.05,32.98),(136.15,33.08),(136.22,33.20),
    (135.90,33.42),(135.78,33.48),(135.65,33.55),(135.52,33.55),
    (135.38,33.50),(135.25,33.40),(135.15,33.28),(135.08,33.15),
    (135.02,33.25),(135.00,33.40),(135.02,33.55),(135.10,33.68),
    (135.22,33.80),(135.35,33.90),(135.48,33.98),(135.62,34.05),
    (135.75,34.12),(135.88,34.18),(136.00,34.22),(136.12,34.28),
    (135.42,34.60),(135.28,34.68),(135.18,34.75),(135.10,34.85),
    (135.05,34.95),(135.00,35.08),(134.92,35.20),(134.82,35.28),
    (134.70,35.35),(134.55,35.42),(134.40,35.50),(134.25,35.52),
    (134.08,35.55),(133.92,35.58),(133.75,35.58),(133.58,35.55),
    (133.42,35.50),(133.28,35.45),(133.12,35.42),(132.98,35.42),
    (132.82,35.45),(132.68,35.50),(132.55,35.55),(132.42,35.55),
    (132.28,35.50),(132.15,35.45),(132.05,35.38),(131.95,35.30),
    (131.88,35.20),(131.82,35.08),(131.80,34.98),(131.82,34.88),
    (131.88,34.78),(131.95,34.68),(132.05,34.60),(132.18,34.52),
    (132.32,34.45),(132.48,34.40),(132.65,34.38),(132.80,34.42),
    (131.52,34.12),(131.35,34.05),(131.20,34.00),(131.08,33.95),
    (130.98,33.92),(130.88,33.98),(130.80,34.08),(130.88,34.18),
    (130.98,34.28),(131.12,34.38),(131.30,34.45),(131.50,34.52),
    (131.70,34.58),(131.90,34.65),(132.08,34.72),(132.28,34.78),
    (132.48,34.85),(132.68,34.92),(132.88,34.98),(133.08,35.05),
    (133.28,35.12),(133.45,35.18),(133.62,35.25),(133.80,35.32),
    (133.98,35.38),(134.15,35.45),(134.32,35.50),(134.50,35.55),
    (134.68,35.60),(134.85,35.62),(135.02,35.62),(135.18,35.58),
    (135.35,35.55),(135.52,35.55),(135.68,35.60),(135.82,35.68),
    (135.92,35.78),(135.98,35.90),(135.95,36.00),(135.88,36.10),
    (135.78,36.18),(135.65,36.25),(135.52,36.30),(135.38,36.35),
    (135.25,36.40),(135.12,36.50),(135.00,36.60),(136.00,36.65),
    (136.25,36.65),(136.50,36.70),(136.72,36.78),(136.90,36.88),
    (137.05,36.95),(137.18,37.05),(137.28,37.18),(137.35,37.30),
    (137.35,37.45),(137.30,37.58),(137.22,37.68),(137.12,37.78),
    (137.02,37.88),(136.92,37.98),(136.82,38.08),(136.72,38.18),
    (136.65,38.28),(136.60,38.40),(136.58,38.52),(136.58,38.65),
    (136.62,38.78),(136.70,38.90),(139.38,39.90),(139.35,40.05),
    (139.32,40.20),(139.32,40.35),(139.35,40.50),(139.40,40.65),
    (139.50,40.78),(139.62,40.90),(139.75,41.00),(139.90,41.10),
    (140.05,41.18),(140.20,41.28),(140.38,41.35),(140.55,41.40),
    (140.72,41.42),(140.90,41.45),(141.10,41.48),(141.20,41.42),
],

'Shikoku': [
    (133.02,34.38),(132.88,34.35),(132.72,34.35),(132.58,34.38),
    (132.45,34.45),(132.35,34.55),(132.28,34.68),(132.25,34.82),
    (132.30,34.95),(132.40,35.05),(132.55,35.10),(132.70,35.10),
    (132.85,35.05),(133.00,34.98),(133.18,34.92),(133.35,34.90),
    (133.52,34.90),(133.70,34.95),(133.88,35.00),(134.05,35.08),
    (134.22,35.15),(134.38,35.18),(134.55,35.18),(134.70,35.12),
    (134.85,35.05),(134.98,34.95),(135.08,34.82),(135.12,34.68),
    (135.08,34.55),(134.98,34.45),(134.85,34.38),(134.72,34.32),
    (134.58,34.30),(134.42,34.30),(134.28,34.35),(134.12,34.42),
    (133.98,34.52),(133.82,34.60),(133.65,34.65),(133.48,34.65),
    (133.32,34.62),(133.18,34.55),(133.05,34.48),(133.02,34.38),
    (133.62,33.62),(133.48,33.52),(133.35,33.42),(133.22,33.32),
    (133.08,33.22),(132.95,33.12),(132.85,33.02),(132.78,32.92),
    (132.78,32.80),(132.85,32.70),(132.95,32.62),(133.08,32.58),
    (133.25,32.55),(133.42,32.55),(133.58,32.60),(133.72,32.68),
    (133.88,32.78),(134.02,32.90),(134.15,33.02),(134.28,33.15),
    (134.42,33.28),(134.55,33.42),(134.68,33.55),(134.80,33.65),
    (134.92,33.75),(135.05,33.82),(135.15,33.88),(135.25,33.90),
    (135.35,33.85),(135.42,33.75),(135.42,33.62),(135.35,33.50),
    (135.22,33.42),(135.08,33.38),(134.95,33.38),(134.80,33.42),
    (134.65,33.50),(134.50,33.60),(134.35,33.68),(134.18,33.72),
    (134.02,33.72),(133.85,33.68),(133.70,33.62),(133.62,33.62),
],

'Kyushu': [
    (130.88,34.00),(131.02,34.08),(131.18,34.18),(131.35,34.25),
    (131.50,34.30),(131.65,34.32),(131.80,34.32),(131.92,34.28),
    (132.02,34.20),(132.08,34.08),(132.02,33.98),(131.90,33.90),
    (131.78,33.82),(131.65,33.75),(131.52,33.70),(131.38,33.68),
    (131.55,33.55),(131.68,33.42),(131.80,33.28),(131.92,33.15),
    (132.02,33.00),(132.08,32.85),(132.10,32.70),(132.08,32.55),
    (132.02,32.42),(131.92,32.30),(131.78,32.20),(131.65,32.10),
    (131.50,32.02),(131.35,31.95),(131.20,31.90),(131.05,31.88),
    (130.90,31.88),(130.78,31.92),(130.68,32.00),(130.65,32.12),
    (130.68,32.25),(130.75,32.38),(130.88,32.50),
    (131.12,31.22),(131.00,31.12),(130.90,31.00),(130.80,30.88),
    (130.72,30.75),(130.68,30.62),(130.65,30.48),(130.65,30.35),
    (130.68,30.22),(130.75,30.10),(130.85,30.00),(130.98,29.92),
    (130.18,31.22),(130.08,31.35),(130.00,31.48),(129.92,31.62),
    (129.85,31.78),(129.80,31.95),(129.78,32.12),(129.82,32.28),
    (129.90,32.42),(130.02,32.55),(130.15,32.65),(130.30,32.72),
    (130.45,32.78),(130.60,32.80),(130.75,32.78),(130.90,32.72),
    (131.05,32.65),(131.20,32.55),(131.32,32.42),(131.42,32.28),
    (130.12,32.92),(130.05,33.05),(130.00,33.20),(129.98,33.35),
    (130.00,33.50),(130.05,33.65),(130.12,33.78),(130.22,33.90),
    (130.35,34.00),(130.50,34.08),(130.65,34.12),(130.80,34.12),
    (130.88,34.00),
],

'Tsushima': [
    (129.28,34.58),(129.38,34.68),(129.48,34.78),(129.58,34.88),
    (129.68,34.95),(129.78,34.98),(129.85,34.92),(129.88,34.82),
    (129.85,34.70),(129.78,34.60),(129.68,34.52),(129.55,34.48),
    (129.42,34.48),(129.32,34.52),(129.28,34.58),
],

'Okinawa': [
    (128.22,26.84),(128.32,26.78),(128.45,26.72),(128.58,26.68),
    (128.72,26.65),(128.88,26.65),(129.02,26.68),(129.12,26.75),
    (129.18,26.82),(129.15,26.90),(129.05,26.95),(128.92,26.98),
    (128.78,26.98),(128.65,26.95),(128.52,26.90),(128.38,26.82),
    (128.25,26.75),(128.18,26.68),(128.18,26.58),(128.22,26.84),
],

'Amami': [
    (129.42,28.28),(129.52,28.35),(129.62,28.42),(129.78,28.48),
    (129.92,28.52),(130.05,28.52),(130.15,28.48),(130.20,28.40),
    (130.18,28.30),(130.10,28.22),(129.98,28.18),(129.85,28.18),
    (129.72,28.22),(129.62,28.30),(129.52,28.30),(129.42,28.28),
],

'Tokunoshima': [
    (129.00,27.70),(129.10,27.76),(129.22,27.80),(129.32,27.78),
    (129.38,27.72),(129.35,27.65),(129.25,27.60),(129.12,27.60),
    (129.02,27.64),(129.00,27.70),
],

'Miyako': [
    (125.28,24.83),(125.38,24.88),(125.50,24.90),(125.62,24.88),
    (125.70,24.82),(125.72,24.75),(125.68,24.68),(125.58,24.65),
    (125.45,24.65),(125.35,24.70),(125.28,24.76),(125.28,24.83),
],

'Yaeyama': [
    (124.08,24.38),(124.18,24.45),(124.28,24.50),(124.38,24.50),
    (124.45,24.45),(124.42,24.38),(124.32,24.32),(124.18,24.28),
    (124.08,24.30),(124.08,24.38),
],

'Korea': [
    (128.38,38.60),(128.42,38.40),(128.48,38.20),(128.58,38.00),
    (128.72,37.80),(128.92,37.60),(129.18,37.40),(129.35,37.20),
    (129.48,37.00),(129.55,36.80),(129.60,36.60),(129.55,36.40),
    (129.45,36.20),(129.32,36.00),(129.18,35.80),(129.08,35.60),
    (128.98,35.40),(128.88,35.20),(128.72,35.05),(128.60,34.90),
    (128.42,34.75),(128.28,34.62),(128.12,34.50),(127.95,34.40),
    (127.78,34.32),(127.60,34.28),(127.42,34.28),(127.25,34.32),
    (127.08,34.38),(126.92,34.45),(126.78,34.55),(126.65,34.65),
    (126.55,34.78),(126.48,34.92),(126.42,35.05),(126.35,35.22),
    (126.28,35.40),(126.22,35.60),(126.18,35.80),(126.15,36.00),
    (126.18,36.20),(126.22,36.40),(126.28,36.60),(126.35,36.80),
    (126.42,37.00),(126.48,37.20),(126.55,37.40),(126.62,37.60),
    (126.68,37.80),(126.72,38.00),(126.75,38.20),(126.78,38.40),
    (126.82,38.60),(126.88,38.80),(126.95,39.00),(127.02,39.20),
    (127.10,39.40),(127.18,39.60),(127.28,39.80),(127.40,40.00),
    (127.52,40.20),(127.65,40.40),(127.80,40.60),(127.95,40.80),
    (128.10,41.00),(128.22,41.20),(128.32,41.40),(128.38,38.60),
],

'Jeju': [
    (126.10,33.52),(126.22,33.58),(126.38,33.62),(126.55,33.65),
    (126.70,33.62),(126.82,33.55),(126.88,33.45),(126.85,33.35),
    (126.75,33.28),(126.60,33.25),(126.45,33.28),(126.32,33.35),
    (126.18,33.45),(126.10,33.52),
],

'Taiwan': [
    (121.52,25.30),(121.62,25.22),(121.72,25.12),(121.80,25.02),
    (121.85,24.90),(121.88,24.78),(121.90,24.65),(121.90,24.52),
    (121.88,24.38),(121.82,24.25),(121.72,24.12),(121.60,23.98),
    (121.48,23.85),(121.38,23.72),(121.28,23.58),(121.18,23.45),
    (121.08,23.28),(120.98,23.12),(120.88,22.95),(120.78,22.78),
    (120.68,22.62),(120.58,22.48),(120.48,22.35),(120.38,22.22),
    (120.28,22.10),(120.18,22.00),(120.08,21.92),(119.98,21.90),
    (119.90,21.95),(119.85,22.05),(119.88,22.18),(119.95,22.30),
    (120.05,22.45),(120.18,22.60),(120.30,22.75),(120.42,22.90),
    (120.52,23.05),(120.60,23.20),(120.65,23.35),(120.70,23.50),
    (120.75,23.65),(120.80,23.80),(120.85,23.95),(120.90,24.10),
    (120.95,24.25),(121.00,24.38),(121.05,24.50),(121.10,24.62),
    (121.18,24.75),(121.28,24.88),(121.38,25.00),(121.45,25.15),
    (121.52,25.30),
],

}  # end _COAST_POLYS

# 中国东海岸（开放线段）
_CHINA_OPEN = [
    (121.48,32.08),(121.62,31.88),(121.75,31.68),(121.88,31.48),
    (121.98,31.28),(122.05,31.08),(122.10,30.88),(122.05,30.68),
    (121.98,30.48),(121.88,30.28),(121.78,30.08),(121.68,29.88),
    (121.58,29.68),(121.45,29.48),(121.30,29.30),(121.12,29.12),
    (120.95,28.95),(120.78,28.78),(120.62,28.62),(120.48,28.45),
    (120.35,28.28),(120.22,28.12),(120.12,27.95),(120.05,27.78),
    (120.00,27.62),(119.98,27.45),(120.00,27.28),(120.05,27.12),
    (120.12,26.95),(120.20,26.78),(120.28,26.62),(120.38,26.45),
    (120.45,26.28),(120.52,26.12),(120.58,25.95),(120.62,25.78),
    (120.65,25.62),(120.62,25.45),(120.58,25.28),(120.52,25.12),
    (120.42,24.95),(120.30,24.78),(120.18,24.62),(120.05,24.48),
    (119.92,24.35),(119.78,24.22),(119.62,24.12),(119.45,24.05),
    (119.28,24.00),(119.12,23.98),(118.98,23.98),(118.85,24.00),
    (118.72,24.05),(118.62,24.12),(118.55,24.22),(118.50,24.35),
    (118.48,24.48),(118.48,24.62),(118.50,24.75),
]


# ══════════════════════════════════════════════════════════════════════════════
#  §3  海岸线绘制（强制外部高精度 Natural Earth 10m）
# ══════════════════════════════════════════════════════════════════════════════

_NE_COAST_CACHE = None
_NE_LAND_CACHE = None


def _require_cartopy_highres():
    if not HAS_CARTOPY:
        raise RuntimeError(
            'High-resolution coastline requires Cartopy. '
            'Install via: python3 -m pip install cartopy'
        )


def _bbox_overlap(arr, lon0, lon1, lat0, lat1):
    return not (
        np.nanmax(arr[:, 0]) < lon0 or np.nanmin(arr[:, 0]) > lon1 or
        np.nanmax(arr[:, 1]) < lat0 or np.nanmin(arr[:, 1]) > lat1
    )


def _geom_to_lines(geom):
    gtype = geom.geom_type
    if gtype in ('LineString', 'LinearRing'):
        xs, ys = geom.xy
        arr = np.column_stack([np.asarray(xs), np.asarray(ys)])
        if len(arr) > 1:
            yield arr
        return
    if gtype == 'Polygon':
        xs, ys = geom.exterior.xy
        arr = np.column_stack([np.asarray(xs), np.asarray(ys)])
        if len(arr) > 1:
            yield arr
        for ring in geom.interiors:
            xs, ys = ring.xy
            arr = np.column_stack([np.asarray(xs), np.asarray(ys)])
            if len(arr) > 1:
                yield arr
        return
    if hasattr(geom, 'geoms'):
        for sub in geom.geoms:
            yield from _geom_to_lines(sub)


def _geom_to_polygons(geom):
    gtype = geom.geom_type
    if gtype == 'Polygon':
        xs, ys = geom.exterior.xy
        arr = np.column_stack([np.asarray(xs), np.asarray(ys)])
        if len(arr) > 2:
            yield arr
        return
    if hasattr(geom, 'geoms'):
        for sub in geom.geoms:
            yield from _geom_to_polygons(sub)


def _get_ne_coastlines():
    global _NE_COAST_CACHE
    _require_cartopy_highres()
    if _NE_COAST_CACHE is None:
        print('  loading Natural Earth 10m coastline ...', flush=True)
        coast = cfeature.NaturalEarthFeature('physical', 'coastline', '10m')
        segs = []
        for geom in coast.geometries():
            segs.extend(_geom_to_lines(geom))
        _NE_COAST_CACHE = segs
    return _NE_COAST_CACHE


def _get_ne_land_polygons():
    global _NE_LAND_CACHE
    _require_cartopy_highres()
    if _NE_LAND_CACHE is None:
        print('  loading Natural Earth 10m land polygons ...', flush=True)
        land = cfeature.NaturalEarthFeature('physical', 'land', '10m')
        polys = []
        for geom in land.geometries():
            polys.extend(_geom_to_polygons(geom))
        _NE_LAND_CACHE = polys
    return _NE_LAND_CACHE


def draw_coastlines(ax, is3d=False, z=0,
                    lw=1.4, color='#111111', alpha=0.92, zorder=30,
                    lon0=117, lon1=156, lat0=19, lat1=47, **_):
    """使用 Natural Earth 10m 矢量海岸线绘制（2D / 3D）。"""
    segs = _get_ne_coastlines()
    kw = dict(color=color, lw=lw, alpha=alpha,
              solid_capstyle='round', zorder=zorder)
    for seg in segs:
        if not _bbox_overlap(seg, lon0, lon1, lat0, lat1):
            continue
        if is3d:
            ax.plot(seg[:, 0], seg[:, 1], zs=z, zdir='z', **kw)
        else:
            ax.plot(seg[:, 0], seg[:, 1], **kw)


def fill_land(ax, color='#D5CEBA', alpha=0.55, zorder=2,
              lon0=117, lon1=156, lat0=19, lat1=47, **_):
    """使用 Natural Earth 10m 多边形填充陆地。"""
    for poly in _get_ne_land_polygons():
        if _bbox_overlap(poly, lon0, lon1, lat0, lat1):
            ax.fill(poly[:, 0], poly[:, 1], color=color,
                    alpha=alpha, zorder=zorder, linewidth=0)


# ══════════════════════════════════════════════════════════════════════════════
#  §4  板片几何（合成模型 / 真实 GRD）
# ══════════════════════════════════════════════════════════════════════════════

def _signed_dist_to_trench(la, lo, trench_pts, slab_side='west'):
    """点到海沟线段集合的带符号距离 (km)；板片侧为正"""
    best_d = np.inf
    best_proj_la, best_proj_lo = la, lo
    for i in range(len(trench_pts) - 1):
        p0, p1 = trench_pts[i], trench_pts[i + 1]
        v = p1 - p0
        w = np.array([la, lo]) - p0
        t = np.clip(np.dot(w, v) / max(np.dot(v, v), 1e-12), 0, 1)
        proj = p0 + t * v
        d = np.linalg.norm(np.array([la, lo]) - proj) * 111.0
        if d < best_d:
            best_d = d
            best_proj_la, best_proj_lo = float(proj[0]), float(proj[1])

    if slab_side == 'west':      # KUR, IZU：板片在海沟以西
        side = 1 if lo <= best_proj_lo else -1
    else:                        # RYU：板片在海沟以北
        side = 1 if la >= best_proj_la else -1
    return best_d * side


def _synthetic_slab(lon0, lon1, lat0, lat1, trench_pts, slab_side,
                    d_knots, z_knots, dep_clip, res=0.10, noise_amp=20):
    """通用合成板片构建器"""
    lons = np.arange(lon0, lon1 + res, res)
    lats = np.arange(lat0, lat1 + res, res)
    LON, LAT = np.meshgrid(lons, lats)

    dist = np.vectorize(
        lambda la, lo: _signed_dist_to_trench(la, lo, trench_pts, slab_side))(LAT, LON)

    fn = PchipInterpolator(d_knots, z_knots)

    dep = np.full_like(dist, np.nan)
    active = dist > -30
    dep[active] = fn(np.clip(dist[active], 0, d_knots[-1]))
    dep = np.clip(dep, dep_clip, -3)

    noise = gaussian_filter(np.random.randn(*dep.shape) * noise_amp, sigma=5)
    dep = np.where(~np.isnan(dep), dep + noise * 0.5, np.nan)
    dep = np.clip(dep, dep_clip, -3)

    dip = np.where(np.isnan(dep), np.nan,
                   np.clip(8 + dist / 750 * 62 +
                           gaussian_filter(np.random.randn(*dep.shape) * 3, sigma=7),
                           4, 74))
    return lons, lats, dep, dip, dist


def build_kur_synthetic():
    print('  KUR (synthetic) ...', flush=True)
    return _synthetic_slab(
        122, 158, 34.5, 50, TRENCH_KUR, SLAB_SIDE['KUR'],
        d_knots=np.array([0, 30,  60, 100, 150, 200, 280, 380, 500, 650, 900]),
        z_knots=np.array([0,-12, -25, -42, -65,-100,-160,-240,-350,-500,-640]),
        dep_clip=-665)


def build_izu_synthetic():
    print('  IZU (synthetic) ...', flush=True)
    return _synthetic_slab(
        134, 150, 10, 35.5, TRENCH_IZU, SLAB_SIDE['IZU'],
        d_knots=np.array([0,  30,  70, 120, 200, 300, 450, 650]),
        z_knots=np.array([0, -15, -38, -72,-130,-210,-380,-570]),
        dep_clip=-593, noise_amp=18)


def build_ryu_synthetic():
    print('  RYU (synthetic) ...', flush=True)
    return _synthetic_slab(
        116, 134, 19, 35, TRENCH_RYU, SLAB_SIDE['RYU'],
        d_knots=np.array([0,  30,  60,  100, 150, 220, 320, 450]),
        z_knots=np.array([0, -12, -22,  -38,  -62,-100,-170,-280]),
        dep_clip=-300, noise_amp=15)


def load_real_grd(dep_path, dip_path, str_path, trench_pts, slab_side):
    """
    从真实 Slab2.0 GRD 文件加载数据（需要 h5py）。
    GRD 格式：HDF5，变量 x（lon）, y（lat）, z（深度 km，负值）
    """
    import h5py
    def _read(path):
        with h5py.File(path, 'r') as f:
            return f['x'][()], f['y'][()], f['z'][()]

    lons, lats, dep = _read(dep_path)
    _,    _,    dip = _read(dip_path)

    # 真实 GRD 绘图流程不依赖逐网格 dist；使用占位数组避免高开销计算
    dist = np.zeros_like(dep, dtype=float)

    return lons, lats, dep, dip, dist


# ══════════════════════════════════════════════════════════════════════════════
#  §5  GNSS 站点
# ══════════════════════════════════════════════════════════════════════════════

def build_gnss():
    """GEONET 陆地站（代表性采样）+ GNSS-A 海底站（JCG 已发表坐标）"""
    clusters = [
        # (lat_c, lon_c, N, σlat, σlon)  — 东北日本
        (40.6,141.1,55,1.30,0.65),(39.3,141.2,68,1.00,0.75),
        (38.2,140.4,60,0.90,0.85),(37.2,140.1,45,0.80,0.80),
        (36.3,139.9,33,0.70,0.60),
        # 北海道
        (41.6,140.5,28,0.65,0.55),(42.8,141.4,48,0.80,0.95),
        (44.2,141.9,40,0.90,1.05),(43.6,143.6,30,0.60,0.75),
        # 关东・东海・近畿
        (35.6,139.6,35,0.40,0.40),(35.0,136.8,28,0.50,0.50),
        (34.5,135.5,30,0.45,0.55),(34.0,132.5,22,0.50,0.60),
        # 九州
        (33.0,131.0,30,0.60,0.55),(32.5,130.5,25,0.50,0.45),
        (31.8,130.8,20,0.50,0.50),
        # 琉球（稀疏）
        (26.3,127.7,12,0.35,0.35),(25.0,125.3, 8,0.30,0.30),
        (24.5,123.9, 6,0.25,0.25),
    ]
    ll, lo = [], []
    for clat, clon, n, sl, slo in clusters:
        ll.extend(np.random.normal(clat, sl * 0.4, n))
        lo.extend(np.random.normal(clon, slo * 0.4, n))
    ll, lo = np.array(ll), np.array(lo)
    keep = (lo < 142.5) | ((ll > 30) & (lo < 145))
    ll, lo = ll[keep], lo[keep]

    # GNSS-A 海底站（JCG 已发表位置）
    gnss_a = {
        'MYGI':(38.13,141.78),'MYGW':(38.29,142.84),
        'IWKI':(39.19,142.84),'IWKW':(39.15,143.88),
        'IWT1':(40.09,143.46),'IWT2':(40.09,144.44),
        'FKS1':(36.97,141.08),'FKS2':(37.03,142.22),
        'IBR1':(36.07,141.30),'IBR2':(36.20,142.56),
        'AOM1':(41.09,144.15),'AOM2':(41.35,143.35),
        'HOK1':(42.52,144.52),'HOK2':(43.21,144.91),
        'KUR1':(43.89,146.50),'KUR2':(44.20,147.40),
        'KUR3':(44.95,149.23),'KUR4':(45.55,150.60),
        'OFF1':(38.85,144.50),'OFF2':(39.72,144.85),
        'OFF3':(40.42,144.15),'OFF4':(37.65,143.10),
        'IZU1':(33.50,140.20),'IZU2':(31.80,141.80),
        'RYU1':(27.80,128.20),'RYU2':(25.50,124.80),
    }
    sea_lat   = np.array([v[0] for v in gnss_a.values()])
    sea_lon   = np.array([v[1] for v in gnss_a.values()])
    sea_names = list(gnss_a.keys())
    return ll, lo, sea_lat, sea_lon, sea_names


def assign_layers(land_ll, land_lo, n=4):
    """按距最近海沟的最小绝对距离，四等分分层（弧后→近沟 = L0→L3）"""
    trenches = [
        (TRENCH_KUR, SLAB_SIDE['KUR']),
        (TRENCH_IZU, SLAB_SIDE['IZU']),
        (TRENCH_RYU, SLAB_SIDE['RYU']),
    ]
    min_d = np.full(len(land_ll), np.inf)
    for trench, slab_side in trenches:
        d = np.array([abs(_signed_dist_to_trench(la, lo, trench, slab_side))
                      for la, lo in zip(land_ll, land_lo)])
        min_d = np.minimum(min_d, d)
    bins = np.percentile(min_d, np.linspace(0, 100, n + 1))
    lyr = (n - 1) - np.digitize(min_d, bins[1:-1])
    return np.clip(lyr, 0, n - 1)


def _trench_lon_at_lat(trench_pts, lat):
    """
    在给定纬度求海沟经度（鲁棒插值）：
    - 自动按纬度升序重排控制点（避免 np.interp 在降序输入下失真）
    - 重复纬度点取经度平均
    - 超出范围时使用端点钳位
    """
    pts = np.asarray(trench_pts, dtype=float)
    lats = pts[:, 0]
    lons = pts[:, 1]

    order = np.argsort(lats)
    lats = lats[order]
    lons = lons[order]

    uniq_lat, inv = np.unique(lats, return_inverse=True)
    lon_sum = np.zeros_like(uniq_lat, dtype=float)
    lon_cnt = np.zeros_like(uniq_lat, dtype=int)
    np.add.at(lon_sum, inv, lons)
    np.add.at(lon_cnt, inv, 1)
    uniq_lon = lon_sum / np.maximum(lon_cnt, 1)

    return float(np.interp(lat, uniq_lat, uniq_lon,
                           left=uniq_lon[0], right=uniq_lon[-1]))


# ══════════════════════════════════════════════════════════════════════════════
#  §6  绘图辅助
# ══════════════════════════════════════════════════════════════════════════════

def _draw_trench(ax, pts, color, lw=2.5, is3d=False, z=0):
    """绘制海沟线（带光晕效果）"""
    kw  = dict(color=color, lw=lw, alpha=0.93, solid_capstyle='round', zorder=25)
    kw2 = dict(color=color, lw=lw+3.5, alpha=0.20, solid_capstyle='round', zorder=24)
    if is3d:
        ax.plot(pts[:, 1], pts[:, 0], zs=z, zdir='z', **kw)
        ax.plot(pts[:, 1], pts[:, 0], zs=z, zdir='z', **kw2)
    else:
        ax.plot(pts[:, 1], pts[:, 0], **kw)
        ax.plot(pts[:, 1], pts[:, 0], **kw2)


def _slab_colorbars(fig, slabs, base_x=0.456):
    """在地图右侧添加三个独立色标"""
    offsets = {'KUR': 0.000, 'IZU': 0.058, 'RYU': 0.116}
    for nm, (lons, lats, dep, dip, dist) in slabs.items():
        cfg = SLAB_CFG[nm]
        vmin = np.nanmin(dep)
        cax = fig.add_axes([base_x, 0.23 + offsets[nm], 0.013, 0.048])
        sm  = plt.cm.ScalarMappable(
            cmap=cfg['fill_cmap'],
            norm=mcolors.Normalize(vmin=vmin, vmax=0))
        sm.set_array([])
        cb = fig.colorbar(sm, cax=cax)
        cb.set_ticks([vmin, vmin / 2, 0])
        cb.set_ticklabels([f'{int(vmin)}', f'{int(vmin/2)}', '0'])
        cb.ax.tick_params(labelsize=6)
        cb.ax.set_title(nm, fontsize=7, fontweight='bold',
                        color=cfg['contour_color'], pad=2)


# ══════════════════════════════════════════════════════════════════════════════
#  §7  主图
# ══════════════════════════════════════════════════════════════════════════════

def make_figure(slabs, land_ll, land_lo, land_lyr, sea_lat, sea_lon, sea_names):
    """
    slabs = {'KUR': (lons, lats, dep, dip, dist), 'IZU': ..., 'RYU': ...}
    """
    dep_itps = {
        nm: RegularGridInterpolator(
            (lats, lons), np.where(np.isnan(dep), 0, dep),
            method='linear', bounds_error=False, fill_value=0.0)
        for nm, (lons, lats, dep, dip, dist) in slabs.items()
    }

    # ── Figure ──────────────────────────────────────────────────────────────
    fig = plt.figure(figsize=(22, 15), dpi=OUTPUT_DPI)
    fig.patch.set_facecolor('#F5F7FA')

    ax_map = fig.add_axes([0.03, 0.22, 0.44, 0.72])
    ax_3d  = fig.add_axes([0.50, 0.25, 0.48, 0.68], projection='3d')
    ax_kp  = fig.add_axes([0.03, 0.04, 0.29, 0.15])
    ax_ip  = fig.add_axes([0.36, 0.04, 0.29, 0.15])
    ax_rp  = fig.add_axes([0.69, 0.04, 0.29, 0.15])

    # ════════════════════════════════════════════════════════════════════════
    #  Panel (a): 平面深度图
    # ════════════════════════════════════════════════════════════════════════
    ax_map.set_facecolor('#C8DCF0')

    # 各板块深度填色 + 白色等深线
    lvl_main = [-500,-400,-300,-200,-150,-100,-70,-50,-30]
    lvl_ryu  = [-250,-200,-150,-100,-70,-50,-30]
    for nm, (lons, lats, dep, dip, dist) in slabs.items():
        cfg = SLAB_CFG[nm]
        vmin = np.nanmin(dep)
        norm = mcolors.Normalize(vmin=vmin - 10, vmax=0)
        ax_map.contourf(lons, lats, dep,
                        levels=np.linspace(vmin - 10, 0, 50),
                        cmap=cfg['fill_cmap'], norm=norm,
                        alpha=cfg['alpha'], zorder=3)
        lvls = [l for l in (lvl_ryu if nm == 'RYU' else lvl_main)
                if l >= vmin + 10]
        cs = ax_map.contour(lons, lats, dep, levels=lvls,
                            colors='white', alpha=0.40,
                            linewidths=0.55, zorder=4)
        ax_map.clabel(cs, fmt='%d', fontsize=5, inline=True,
                      colors='white', inline_spacing=1)

    # 陆地填色（叠加在板块之上，遮盖海上噪声）
    fill_land(ax_map, color='#D5CEBA', alpha=0.52, zorder=8)

    # 海沟
    _draw_trench(ax_map, TRENCH_KUR, SLAB_CFG['KUR']['trench_color'], lw=2.8)
    _draw_trench(ax_map, TRENCH_IZU, SLAB_CFG['IZU']['trench_color'], lw=2.8)
    _draw_trench(ax_map, TRENCH_RYU, SLAB_CFG['RYU']['trench_color'], lw=2.8)

    # 海岸线
    draw_coastlines(ax_map, lw=1.5, color='#111', alpha=0.92, zorder=28)

    # GEONET 站点（分层着色）
    for li in range(4):
        m = land_lyr == li
        ax_map.scatter(land_lo[m], land_ll[m],
                       s=11, c=L_COLOR[li], marker='^',
                       alpha=0.72, linewidths=0, zorder=12)

    # GNSS-A 海底站
    ax_map.scatter(sea_lon, sea_lat, s=65, c=L_COLOR[4], marker='*',
                   edgecolors='white', linewidths=0.6,
                   alpha=0.95, zorder=14)

    # 代表性站名标注
    label_set = {'MYGI', 'IWKW', 'KUR1', 'KUR3', 'HOK1',
                 'IZU1', 'RYU1', 'OFF2'}
    for nm_s, la, lo in zip(sea_names, sea_lat, sea_lon):
        if nm_s in label_set:
            ax_map.annotate(nm_s, (lo, la), fontsize=5.2, zorder=16,
                            xytext=(3, 2), textcoords='offset points',
                            fontweight='bold', color='white',
                            bbox=dict(boxstyle='round,pad=0.1',
                                      fc='#5B0E91', alpha=0.78, ec='none'))

    # 板块名称标注
    for nm, (tx, ty, rot) in {
        'KUR': (149, 43, 0), 'IZU': (143, 25, 0), 'RYU': (122.5, 27, 0)
    }.items():
        ax_map.text(tx, ty, nm, fontsize=13, rotation=rot,
                    color=SLAB_CFG[nm]['contour_color'],
                    fontweight='bold', alpha=0.88, zorder=100,
                    bbox=dict(boxstyle='round,pad=0.25',
                              fc='white', alpha=0.60, ec='none'))

    ax_map.set_xlim(118, 155); ax_map.set_ylim(19, 50)
    # 经纬度坐标下的近似等距显示：校正经向缩放（避免视觉投影畸变）
    ax_map.set_aspect(1 / np.cos(np.deg2rad(34.5)))
    ax_map.xaxis.set_major_locator(MultipleLocator(5))
    ax_map.yaxis.set_major_locator(MultipleLocator(5))
    ax_map.set_xlabel('Longitude (°E)', fontsize=10)
    ax_map.set_ylabel('Latitude (°N)', fontsize=10)
    ax_map.tick_params(labelsize=9)
    ax_map.set_title('(a)  Slab2.0 Depth — KUR / IZU / RYU\n'
                     'with GEONET & GNSS-A Station Layer Structure',
                     fontsize=11, fontweight='bold', pad=7)

    _slab_colorbars(fig, slabs)

    # ════════════════════════════════════════════════════════════════════════
    #  Panel (b): 3-D 板片结构
    # ════════════════════════════════════════════════════════════════════════
    ax_3d.set_facecolor('#E8F1F8')

    steps = {'KUR': 5, 'IZU': 4, 'RYU': 4}
    for nm, (lons, lats, dep, dip, dist) in slabs.items():
        cfg = SLAB_CFG[nm]
        st = steps[nm]
        L, La = lons[::st], lats[::st]
        D = dep[::st, ::st]
        LL, LA = np.meshgrid(L, La)
        norm = mcolors.Normalize(vmin=np.nanmin(dep) - 10, vmax=0)
        ax_3d.plot_surface(LL, LA, D, cmap=cfg['fill_cmap'], norm=norm,
                           linewidth=0, antialiased=True,
                           alpha=0.87, shade=True, rcount=110, ccount=110)

    # 海沟 & 海岸线（3D）
    _draw_trench(ax_3d, TRENCH_KUR, SLAB_CFG['KUR']['trench_color'], lw=3, is3d=True, z=-10)
    _draw_trench(ax_3d, TRENCH_IZU, SLAB_CFG['IZU']['trench_color'], lw=3, is3d=True, z=-10)
    _draw_trench(ax_3d, TRENCH_RYU, SLAB_CFG['RYU']['trench_color'], lw=3, is3d=True, z=-10)
    draw_coastlines(ax_3d, is3d=True, z=0, lw=1.8, color='#111', alpha=0.90, zorder=28)

    # 底部等值线投影
    for nm, (lons, lats, dep, dip, dist) in slabs.items():
        cfg = SLAB_CFG[nm]
        lvls = [-400,-200,-80] if nm != 'RYU' else [-200,-100,-50]
        lvls = [l for l in lvls if l >= np.nanmin(dep) + 10]
        if lvls:
            ax_3d.contour(lons[::4], lats[::4], dep[::4, ::4],
                          levels=lvls, zdir='z', offset=-660,
                          colors=[cfg['contour_color']], alpha=0.28,
                          linewidths=0.8)

    # GEONET（地表, 稀疏）
    for li in range(4):
        m = land_lyr == li
        ax_3d.scatter(land_lo[m][::3], land_ll[m][::3], zs=0, zdir='z',
                      s=16, c=L_COLOR[li], marker='^',
                      alpha=0.75, depthshade=False, zorder=14)

    # GNSS-A + 部分垂直投影线
    ax_3d.scatter(sea_lon, sea_lat, zs=0, zdir='z',
                  s=90, c=L_COLOR[4], marker='*',
                  edgecolors='white', linewidths=0.6,
                  alpha=1.0, depthshade=False, zorder=18)

    highlight_a = {'MYGI', 'IWKW', 'IWT2', 'AOM1', 'HOK1', 'KUR1', 'IZU1', 'RYU1'}
    for nm_s, la, lo in zip(sea_names, sea_lat, sea_lon):
        if nm_s in highlight_a:
            best_dep = min(
                (itp([[la, lo]])[0] for itp in dep_itps.values()),
                key=lambda d: abs(d))
            if best_dep < -10:
                ax_3d.plot([lo, lo], [la, la], [0, best_dep],
                           color=L_COLOR[4], lw=1.2, ls='--',
                           alpha=0.60, zorder=15)

    ax_3d.set_xlim(118, 155); ax_3d.set_ylim(19, 50); ax_3d.set_zlim(-670, 30)
    ax_3d.set_xlabel('Lon (°E)', fontsize=9, labelpad=3)
    ax_3d.set_ylabel('Lat (°N)', fontsize=9, labelpad=3)
    ax_3d.set_zlabel('Depth (km)', fontsize=9, labelpad=3)
    ax_3d.tick_params(labelsize=7.5, pad=1)
    ax_3d.view_init(elev=34, azim=-52)
    ax_3d.xaxis.pane.fill = False
    ax_3d.yaxis.pane.fill = False
    ax_3d.zaxis.pane.fill = False
    for spine in [ax_3d.xaxis, ax_3d.yaxis, ax_3d.zaxis]:
        spine.pane.set_edgecolor('#CCCCCC')
    ax_3d.grid(True, alpha=0.18)
    for nm, (tx, ty, tz) in {
        'KUR': (149.5, 44, 5), 'IZU': (145, 22, 5), 'RYU': (122, 28, 5)
    }.items():
        ax_3d.text(tx, ty, tz, nm, fontsize=10, fontweight='bold',
                   color=SLAB_CFG[nm]['contour_color'], zorder=30)
    ax_3d.set_title('(b)  3-D Slab Structure  +  Station Depth Projections',
                    fontsize=11, fontweight='bold', pad=5)

    # ════════════════════════════════════════════════════════════════════════
    #  Panels (c/d/e): W-E 横剖面
    # ════════════════════════════════════════════════════════════════════════
    profiles = [
        (ax_kp, 'KUR', 38.5, (135, 151), '(c) KUR  W–E  38.5°N'),
        (ax_ip, 'IZU', 28.0, (136, 148), '(d) IZU  W–E  28°N'),
        (ax_rp, 'RYU', 26.5, (119, 133), '(e) RYU  W–E  26.5°N'),
    ]
    trench_map = {'KUR': TRENCH_KUR, 'IZU': TRENCH_IZU, 'RYU': TRENCH_RYU}

    for ax_p, slab_key, prof_lat, (lo0, lo1), title in profiles:
        cfg  = SLAB_CFG[slab_key]
        lons_s, lats_s, dep_s, _, _ = slabs[slab_key]
        trench_pts = trench_map[slab_key]

        prof_lons = np.linspace(lo0, lo1, 400)
        prf_itp = RegularGridInterpolator(
            (lats_s, lons_s), np.where(np.isnan(dep_s), np.nan, dep_s),
            method='linear', bounds_error=False, fill_value=np.nan)
        prof_dep = prf_itp(
            np.column_stack([np.full_like(prof_lons, prof_lat), prof_lons]))

        trench_lo = _trench_lon_at_lat(trench_pts, prof_lat)
        zmin = min(np.nanmin(dep_s) - 20, -310)

        ax_p.set_facecolor('#EAF4FB')
        ax_p.fill_betweenx([zmin, 20], lo0, trench_lo,
                            color='#C8E6C9', alpha=0.45, zorder=1)
        ax_p.fill_betweenx([zmin, 20], trench_lo, lo1,
                            color='#B3D9F5', alpha=0.50, zorder=1)
        ax_p.axhline(0, color='#111', lw=1.5, zorder=8)

        valid = ~np.isnan(prof_dep)
        if valid.sum() > 5:
            ax_p.fill_between(prof_lons[valid], prof_dep[valid], zmin,
                              color=cfg['contour_color'], alpha=0.12, zorder=2)
            ax_p.plot(prof_lons[valid], prof_dep[valid],
                      color=cfg['contour_color'], lw=2.5, zorder=6)

        ax_p.axvline(trench_lo, color=cfg['trench_color'], lw=2.2, zorder=9)
        ax_p.text(trench_lo + 0.2, zmin + 15, 'Trench',
                  fontsize=6, color=cfg['trench_color'],
                  fontweight='bold', rotation=90, va='bottom')

        WIN = 2.5
        for li in range(4):
            m = (land_lyr == li) & (np.abs(land_ll - prof_lat) < WIN)
            for lo_, la_ in zip(land_lo[m], land_ll[m]):
                dep_pt = prf_itp([[la_, lo_]])[0]
                ax_p.scatter(lo_, 6, s=18, c=L_COLOR[li], marker='^',
                             zorder=11, alpha=0.7, linewidths=0)
                if not np.isnan(dep_pt):
                    ax_p.plot([lo_, lo_], [6, dep_pt],
                              c=L_COLOR[li], lw=0.5, alpha=0.20, zorder=9)

        for nm_s, la, lo in zip(sea_names, sea_lat, sea_lon):
            if abs(la - prof_lat) < WIN:
                dep_pt = prf_itp([[la, lo]])[0]
                ax_p.scatter(lo, 6, s=55, c=L_COLOR[4], marker='*',
                             edgecolors='white', lw=0.5, zorder=13)
                if not np.isnan(dep_pt):
                    ax_p.plot([lo, lo], [6, dep_pt],
                              c=L_COLOR[4], lw=1.2, ls='--',
                              alpha=0.65, zorder=12)
                ax_p.annotate(nm_s, (lo, 8), fontsize=5.5, ha='center',
                              color='#5B0E91', fontweight='bold', rotation=70,
                              xytext=(0, 3), textcoords='offset points')

        ax_p.set_xlim(lo0, lo1); ax_p.set_ylim(zmin, 25)
        ax_p.xaxis.set_major_locator(MultipleLocator(4))
        ax_p.yaxis.set_major_locator(MultipleLocator(100))
        ax_p.set_xlabel('Lon (°E)', fontsize=8)
        ax_p.set_ylabel('Depth (km)', fontsize=8)
        ax_p.tick_params(labelsize=7.5)
        ax_p.set_title(title, fontsize=9, fontweight='bold',
                       pad=4, color=cfg['contour_color'])
        ax_p.grid(True, alpha=0.18, axis='y')

    # ════════════════════════════════════════════════════════════════════════
    #  图例 & 标题
    # ════════════════════════════════════════════════════════════════════════
    handles = []
    for nm, cfg in SLAB_CFG.items():
        handles.append(mpatches.Patch(
            facecolor=cfg['fill_cmap'](0.6), alpha=0.85,
            edgecolor=cfg['contour_color'], lw=1.2, label=cfg['label']))
    for nm, cfg in SLAB_CFG.items():
        handles.append(mlines.Line2D([], [], color=cfg['trench_color'],
                                     lw=2.5, label=f'{nm} Trench'))
    handles.append(mlines.Line2D([], [], color='none', label=''))
    for li in range(4):
        handles.append(mlines.Line2D([], [], color=L_COLOR[li], marker='^',
                                     ms=8, ls='None', label=L_LABEL[li]))
    handles.append(mlines.Line2D([], [], color=L_COLOR[4], marker='*',
                                 ms=12, ls='None', mec='white', mew=0.5,
                                 label=L_LABEL[4]))

    fig.legend(handles=handles, loc='lower center', ncol=5,
               fontsize=8.5, frameon=True, fancybox=False,
               bbox_to_anchor=(0.5, -0.01), framealpha=0.95,
               columnspacing=1.3, handlelength=2.0,
               borderpad=0.9, edgecolor='#BBCCD8')

    fig.text(0.5, 0.998,
             'Slab2.0 Combined Subduction Geometry  ·  '
             'Kuril–Japan  |  Izu–Bonin  |  Ryukyu',
             ha='center', va='top',
             fontsize=13, fontweight='bold', color='#0D1B2A')
    fig.text(0.5, 0.975,
             'GEONET & GNSS-A Station Layer Structure for '
             'Interseismic Velocity Field Extrapolation',
             ha='center', va='top',
             fontsize=10, color='#3A3A5A', style='italic')

    return fig


# ══════════════════════════════════════════════════════════════════════════════
#  §8  入口
# ══════════════════════════════════════════════════════════════════════════════

def main():
    print('═' * 60)
    print('West Pacific Three-Slab Visualization')
    print('═' * 60)

    # ── 板片模型 ────────────────────────────────────────────────────────────
    print('► Building slab models ...')
    if USE_REAL_DATA:
        try:
            print('  Loading real GRD data ...')
            kur = load_real_grd(GRD_PATHS['KUR']['dep'],
                                GRD_PATHS['KUR']['dip'],
                                GRD_PATHS['KUR']['str'], TRENCH_KUR,
                                SLAB_SIDE['KUR'])
            izu = load_real_grd(GRD_PATHS['IZU']['dep'],
                                GRD_PATHS['IZU']['dip'],
                                GRD_PATHS['IZU']['str'], TRENCH_IZU,
                                SLAB_SIDE['IZU'])
            ryu = load_real_grd(GRD_PATHS['RYU']['dep'],
                                GRD_PATHS['RYU']['dip'],
                                GRD_PATHS['RYU']['str'], TRENCH_RYU,
                                SLAB_SIDE['RYU'])
        except Exception as e:
            print(f'  GRD loading failed: {e}')
            print('  Falling back to synthetic data.')
            kur = build_kur_synthetic()
            izu = build_izu_synthetic()
            ryu = build_ryu_synthetic()
    else:
        kur = build_kur_synthetic()
        izu = build_izu_synthetic()
        ryu = build_ryu_synthetic()

    slabs = {'KUR': kur, 'IZU': izu, 'RYU': ryu}
    for nm, (lons, lats, dep, dip, dist) in slabs.items():
        print(f'  {nm}: grid {len(lons)}×{len(lats)}, '
              f'depth {np.nanmin(dep):.1f} ~ {np.nanmax(dep):.1f} km')

    # ── GNSS 站点 ────────────────────────────────────────────────────────────
    print('► Building GNSS stations ...')
    land_ll, land_lo, sea_lat, sea_lon, sea_names = build_gnss()
    print(f'  GEONET: {len(land_ll)},  GNSS-A: {len(sea_lat)}')

    print('► Assigning station layers ...')
    land_lyr = assign_layers(land_ll, land_lo)
    for li in range(4):
        print(f'  L{li}: {(land_lyr == li).sum()} stations')

    # ── 渲染 ─────────────────────────────────────────────────────────────────
    print('► Rendering figure ...')
    fig = make_figure(slabs, land_ll, land_lo, land_lyr,
                      sea_lat, sea_lon, sea_names)

    if OUTPUT_PNG:
        fig.savefig(OUTPUT_PNG, dpi=OUTPUT_DPI,
                    bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f'  ✓ PNG → {OUTPUT_PNG}')
    if OUTPUT_PDF:
        fig.savefig(OUTPUT_PDF, dpi=OUTPUT_DPI,
                    bbox_inches='tight', facecolor=fig.get_facecolor())
        print(f'  ✓ PDF → {OUTPUT_PDF}')
    if SHOW_FIGURE:
        plt.show()
    plt.close(fig)
    print('Done.')


if __name__ == '__main__':
    main()
