"""
地形数据处理工具库

提供常用的地形数据处理和分析函数
"""

import numpy as np
from scipy import ndimage
from typing import Tuple, Optional


def read_dem_from_ascii(filepath: str) -> Tuple[np.ndarray, dict]:
    """
    从ASCII格式读取DEM数据
    
    Args:
        filepath: 文件路径
    
    Returns:
        dem_data: DEM数据数组
        metadata: 元数据字典
    """
    metadata = {}
    
    with open(filepath, 'r') as f:
        # 读取头部信息
        for _ in range(6):
            line = f.readline().strip().split()
            key = line[0].lower()
            value = float(line[1]) if '.' in line[1] else int(line[1])
            metadata[key] = value
        
        # 读取数据
        data = []
        for line in f:
            row = [float(x) for x in line.strip().split()]
            data.append(row)
    
    dem_data = np.array(data)
    
    # 处理NODATA值
    if 'nodata_value' in metadata:
        nodata = metadata['nodata_value']
        dem_data[dem_data == nodata] = np.nan
    
    return dem_data, metadata


def write_dem_to_ascii(filepath: str, dem_data: np.ndarray, metadata: dict):
    """
    将DEM数据写入ASCII格式
    
    Args:
        filepath: 输出文件路径
        dem_data: DEM数据数组
        metadata: 元数据字典
    """
    with open(filepath, 'w') as f:
        # 写入头部
        f.write(f"ncols         {metadata.get('ncols', dem_data.shape[1])}\n")
        f.write(f"nrows         {metadata.get('nrows', dem_data.shape[0])}\n")
        f.write(f"xllcorner     {metadata.get('xllcorner', 0.0)}\n")
        f.write(f"yllcorner     {metadata.get('yllcorner', 0.0)}\n")
        f.write(f"cellsize      {metadata.get('cellsize', 1.0)}\n")
        f.write(f"NODATA_value  {metadata.get('nodata_value', -9999)}\n")
        
        # 写入数据
        for row in dem_data:
            line = ' '.join([str(x) if not np.isnan(x) else str(metadata.get('nodata_value', -9999)) 
                           for x in row])
            f.write(line + '\n')


def interpolate_missing_values(dem_data: np.ndarray, method='linear') -> np.ndarray:
    """
    插值填充缺失值
    
    Args:
        dem_data: 带有NaN的DEM数据
        method: 插值方法 ('linear', 'cubic', 'nearest')
    
    Returns:
        插值后的DEM数据
    """
    from scipy.interpolate import griddata
    
    # 获取有效数据的坐标和值
    rows, cols = dem_data.shape
    y_indices, x_indices = np.mgrid[0:rows, 0:cols]
    
    valid_mask = ~np.isnan(dem_data)
    valid_points = np.column_stack((y_indices[valid_mask], x_indices[valid_mask]))
    valid_values = dem_data[valid_mask]
    
    # 插值点
    all_points = np.column_stack((y_indices.ravel(), x_indices.ravel()))
    
    # 执行插值
    interpolated = griddata(valid_points, valid_values, all_points, method=method)
    interpolated = interpolated.reshape(dem_data.shape)
    
    return interpolated


def smooth_dem(dem_data: np.ndarray, sigma=1.0) -> np.ndarray:
    """
    对DEM数据进行平滑处理
    
    Args:
        dem_data: DEM数据
        sigma: 高斯滤波器标准差
    
    Returns:
        平滑后的DEM数据
    """
    return ndimage.gaussian_filter(dem_data, sigma=sigma)


def resample_dem(dem_data: np.ndarray, scale_factor: float) -> np.ndarray:
    """
    重采样DEM数据
    
    Args:
        dem_data: 原始DEM数据
        scale_factor: 缩放因子（>1放大，<1缩小）
    
    Returns:
        重采样后的DEM数据
    """
    from scipy.ndimage import zoom
    return zoom(dem_data, scale_factor, order=3)


def extract_profile(dem_data: np.ndarray, start_point: Tuple[int, int], 
                    end_point: Tuple[int, int], num_points: int = 100) -> Tuple[np.ndarray, np.ndarray]:
    """
    提取地形剖面
    
    Args:
        dem_data: DEM数据
        start_point: 起点坐标 (row, col)
        end_point: 终点坐标 (row, col)
        num_points: 采样点数量
    
    Returns:
        distances: 距离数组
        elevations: 高程数组
    """
    from scipy.ndimage import map_coordinates
    
    y0, x0 = start_point
    y1, x1 = end_point
    
    # 生成剖面线上的点
    y_coords = np.linspace(y0, y1, num_points)
    x_coords = np.linspace(x0, x1, num_points)
    
    # 插值获取高程值
    coords = np.vstack([y_coords, x_coords])
    elevations = map_coordinates(dem_data, coords, order=1)
    
    # 计算距离
    distances = np.linspace(0, np.sqrt((y1-y0)**2 + (x1-x0)**2), num_points)
    
    return distances, elevations


def calculate_volume(dem_data: np.ndarray, base_level: float, cell_size: float) -> float:
    """
    计算DEM相对于基准面的体积
    
    Args:
        dem_data: DEM数据
        base_level: 基准面高程
        cell_size: 栅格单元大小
    
    Returns:
        体积（立方米）
    """
    height_diff = dem_data - base_level
    volume = np.sum(height_diff[height_diff > 0]) * (cell_size ** 2)
    return volume


def detect_peaks(dem_data: np.ndarray, min_height: float = 0, 
                min_distance: int = 5) -> list:
    """
    检测地形峰值点
    
    Args:
        dem_data: DEM数据
        min_height: 最小高程阈值
        min_distance: 峰值之间的最小距离
    
    Returns:
        峰值点列表 [(row, col, elevation), ...]
    """
    from scipy.ndimage import maximum_filter
    
    # 局部最大值检测
    local_max = (dem_data == maximum_filter(dem_data, size=min_distance))
    
    # 应用高程阈值
    local_max = local_max & (dem_data > min_height)
    
    # 获取峰值坐标和高程
    peaks = []
    for i, j in np.argwhere(local_max):
        peaks.append((i, j, dem_data[i, j]))
    
    return peaks


def classify_terrain_by_slope(dem_data: np.ndarray, cell_size: float = 30) -> np.ndarray:
    """
    基于坡度的简单地形分类
    
    Args:
        dem_data: DEM数据
        cell_size: 栅格单元大小
    
    Returns:
        分类数组 (0=平地, 1=缓坡, 2=陡坡, 3=峭壁)
    """
    # 计算坡度
    dy, dx = np.gradient(dem_data, cell_size)
    slope = np.arctan(np.sqrt(dx**2 + dy**2))
    slope_degrees = np.degrees(slope)
    
    # 分类
    classification = np.zeros_like(dem_data, dtype=int)
    classification[slope_degrees < 5] = 0      # 平地
    classification[(slope_degrees >= 5) & (slope_degrees < 15)] = 1  # 缓坡
    classification[(slope_degrees >= 15) & (slope_degrees < 35)] = 2  # 陡坡
    classification[slope_degrees >= 35] = 3    # 峭壁
    
    return classification


def calculate_terrain_statistics(dem_data: np.ndarray) -> dict:
    """
    计算地形统计信息
    
    Args:
        dem_data: DEM数据
    
    Returns:
        统计信息字典
    """
    stats = {
        'min_elevation': np.nanmin(dem_data),
        'max_elevation': np.nanmax(dem_data),
        'mean_elevation': np.nanmean(dem_data),
        'median_elevation': np.nanmedian(dem_data),
        'std_elevation': np.nanstd(dem_data),
        'elevation_range': np.nanmax(dem_data) - np.nanmin(dem_data),
        'total_cells': dem_data.size,
        'valid_cells': np.sum(~np.isnan(dem_data))
    }
    
    return stats


def generate_hillshade(dem_data: np.ndarray, azimuth: float = 315, 
                       altitude: float = 45, cell_size: float = 1.0) -> np.ndarray:
    """
    生成山体阴影
    
    Args:
        dem_data: DEM数据
        azimuth: 光源方位角（度，北为0）
        altitude: 光源高度角（度）
        cell_size: 栅格单元大小
    
    Returns:
        山体阴影数组（0-255）
    """
    # 转换角度为弧度
    azimuth_rad = np.radians(azimuth)
    altitude_rad = np.radians(altitude)
    
    # 计算坡度和坡向
    dy, dx = np.gradient(dem_data, cell_size)
    slope = np.arctan(np.sqrt(dx**2 + dy**2))
    aspect = np.arctan2(-dy, dx)
    
    # 计算山体阴影
    shaded = (
        np.sin(altitude_rad) * np.sin(slope) +
        np.cos(altitude_rad) * np.cos(slope) *
        np.cos(azimuth_rad - aspect)
    )
    
    # 归一化到0-255
    shaded = (shaded + 1) / 2 * 255
    shaded = np.clip(shaded, 0, 255).astype(np.uint8)
    
    return shaded


def create_colorized_relief(dem_data: np.ndarray, colormap='terrain') -> np.ndarray:
    """
    创建彩色地形图
    
    Args:
        dem_data: DEM数据
        colormap: 颜色映射名称
    
    Returns:
        RGB图像数组
    """
    import matplotlib.cm as cm
    import matplotlib.colors as colors
    
    # 归一化
    norm = colors.Normalize(vmin=np.nanmin(dem_data), vmax=np.nanmax(dem_data))
    
    # 应用颜色映射
    cmap = cm.get_cmap(colormap)
    colored = cmap(norm(dem_data))
    
    # 转换为RGB (去除alpha通道)
    rgb = (colored[:, :, :3] * 255).astype(np.uint8)
    
    return rgb


# 导出所有公共函数
__all__ = [
    'read_dem_from_ascii',
    'write_dem_to_ascii',
    'interpolate_missing_values',
    'smooth_dem',
    'resample_dem',
    'extract_profile',
    'calculate_volume',
    'detect_peaks',
    'classify_terrain_by_slope',
    'calculate_terrain_statistics',
    'generate_hillshade',
    'create_colorized_relief'
]
