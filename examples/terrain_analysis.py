"""
地形分析工具集

演示地形数据制图中的高级分析功能
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.interpolate import griddata


class TerrainAnalyzer:
    """地形分析工具类"""
    
    def __init__(self, dem_data, cell_size=30):
        """
        初始化地形分析器
        
        Args:
            dem_data: DEM数据数组
            cell_size: 栅格单元大小（米）
        """
        self.dem_data = dem_data
        self.cell_size = cell_size
        
    def calculate_slope(self, unit='degree'):
        """
        计算坡度
        
        Args:
            unit: 单位，'degree' 或 'percent'
        
        Returns:
            坡度数组
        """
        dy, dx = np.gradient(self.dem_data, self.cell_size)
        slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
        
        if unit == 'degree':
            slope = np.degrees(slope_rad)
        elif unit == 'percent':
            slope = np.tan(slope_rad) * 100
        else:
            raise ValueError("unit must be 'degree' or 'percent'")
            
        return slope
    
    def calculate_aspect(self):
        """
        计算坡向（0-360度，北为0度，顺时针）
        
        Returns:
            坡向数组
        """
        dy, dx = np.gradient(self.dem_data, self.cell_size)
        aspect = np.arctan2(-dy, dx)
        
        # 转换为地理方位角（北为0度）
        aspect = 90 - np.degrees(aspect)
        aspect[aspect < 0] += 360
        
        return aspect
    
    def calculate_curvature(self):
        """
        计算地形曲率
        
        Returns:
            profile_curvature: 剖面曲率
            plan_curvature: 平面曲率
        """
        # 一阶导数
        gy, gx = np.gradient(self.dem_data, self.cell_size)
        
        # 二阶导数
        gxy_y, gxy_x = np.gradient(gx, self.cell_size)
        gyy_y, gyy_x = np.gradient(gy, self.cell_size)
        
        gxx = gxy_x
        gyy = gyy_y
        gxy = gxy_y
        
        # 计算曲率
        p = gx
        q = gy
        
        # 剖面曲率
        profile_curvature = -2 * (p**2 * gxx + 2*p*q*gxy + q**2*gyy) / \
                           ((p**2 + q**2) * (1 + p**2 + q**2)**1.5)
        
        # 平面曲率
        plan_curvature = 2 * (q**2 * gxx - 2*p*q*gxy + p**2*gyy) / \
                        ((p**2 + q**2)**1.5)
        
        return profile_curvature, plan_curvature
    
    def calculate_roughness(self, window_size=3):
        """
        计算地形粗糙度（TRI - Terrain Ruggedness Index）
        
        Args:
            window_size: 窗口大小
        
        Returns:
            粗糙度数组
        """
        # 计算局部高差
        kernel = np.ones((window_size, window_size))
        kernel[window_size//2, window_size//2] = 0
        
        # 计算邻域内的高程差异
        mean_elevation = ndimage.uniform_filter(self.dem_data, window_size)
        sq_diff = (self.dem_data - mean_elevation) ** 2
        roughness = np.sqrt(ndimage.uniform_filter(sq_diff, window_size))
        
        return roughness
    
    def calculate_tpi(self, window_size=3):
        """
        计算地形位置指数（TPI - Topographic Position Index）
        
        Args:
            window_size: 窗口大小
        
        Returns:
            TPI数组
        """
        mean_elevation = ndimage.uniform_filter(self.dem_data, window_size)
        tpi = self.dem_data - mean_elevation
        
        return tpi
    
    def classify_landform(self):
        """
        基于地形参数进行地形分类
        
        Returns:
            landform_classes: 地形类型数组
            class_names: 类型名称字典
        """
        slope = self.calculate_slope()
        tpi = self.calculate_tpi(window_size=5)
        
        # 地形分类规则
        landform = np.zeros_like(slope, dtype=int)
        
        # 1: 平原（坡度<5°）
        landform[(slope < 5)] = 1
        
        # 2: 缓坡（5°≤坡度<15°）
        landform[(slope >= 5) & (slope < 15)] = 2
        
        # 3: 陡坡（15°≤坡度<35°）
        landform[(slope >= 15) & (slope < 35)] = 3
        
        # 4: 峭壁（坡度≥35°）
        landform[(slope >= 35)] = 4
        
        # 进一步根据TPI细分
        # 5: 山脊（TPI>0.5标准差）
        tpi_std = np.std(tpi)
        landform[(tpi > 0.5 * tpi_std) & (slope >= 15)] = 5
        
        # 6: 谷地（TPI<-0.5标准差）
        landform[(tpi < -0.5 * tpi_std) & (slope < 15)] = 6
        
        class_names = {
            0: '未分类',
            1: '平原',
            2: '缓坡',
            3: '陡坡',
            4: '峭壁',
            5: '山脊',
            6: '谷地'
        }
        
        return landform, class_names
    
    def calculate_viewshed(self, observer_x, observer_y, observer_height=1.7):
        """
        计算可视域分析
        
        Args:
            observer_x: 观察点X坐标
            observer_y: 观察点Y坐标
            observer_height: 观察者高度（米）
        
        Returns:
            可视域布尔数组
        """
        rows, cols = self.dem_data.shape
        viewshed = np.zeros((rows, cols), dtype=bool)
        
        # 观察点高程
        observer_z = self.dem_data[observer_y, observer_x] + observer_height
        
        # 简化的可视域分析（光线追踪）
        for i in range(rows):
            for j in range(cols):
                if i == observer_y and j == observer_x:
                    viewshed[i, j] = True
                    continue
                
                # 计算视线
                num_points = max(abs(i - observer_y), abs(j - observer_x))
                if num_points == 0:
                    continue
                
                x_line = np.linspace(observer_x, j, num_points)
                y_line = np.linspace(observer_y, i, num_points)
                
                # 检查视线是否被阻挡
                visible = True
                target_z = self.dem_data[i, j]
                
                for k in range(1, num_points):
                    x_idx = int(x_line[k])
                    y_idx = int(y_line[k])
                    
                    if 0 <= y_idx < rows and 0 <= x_idx < cols:
                        # 计算视线高度
                        ratio = k / num_points
                        line_z = observer_z + ratio * (target_z - observer_z)
                        
                        # 检查是否被地形阻挡
                        if self.dem_data[y_idx, x_idx] > line_z:
                            visible = False
                            break
                
                viewshed[i, j] = visible
        
        return viewshed
    
    def calculate_flow_direction(self):
        """
        计算水流方向（D8算法）
        
        Returns:
            flow_direction: 水流方向数组（0-7表示8个方向）
        """
        rows, cols = self.dem_data.shape
        flow_direction = np.zeros((rows, cols), dtype=int)
        
        # D8方向编码：0=东, 1=东南, 2=南, 3=西南, 4=西, 5=西北, 6=北, 7=东北
        directions = [
            (0, 1),   # 东
            (1, 1),   # 东南
            (1, 0),   # 南
            (1, -1),  # 西南
            (0, -1),  # 西
            (-1, -1), # 西北
            (-1, 0),  # 北
            (-1, 1)   # 东北
        ]
        
        for i in range(1, rows-1):
            for j in range(1, cols-1):
                max_slope = -np.inf
                max_dir = 0
                
                current_z = self.dem_data[i, j]
                
                # 检查8个方向
                for dir_idx, (di, dj) in enumerate(directions):
                    ni, nj = i + di, j + dj
                    neighbor_z = self.dem_data[ni, nj]
                    
                    # 计算坡度
                    if di != 0 and dj != 0:
                        distance = self.cell_size * np.sqrt(2)
                    else:
                        distance = self.cell_size
                    
                    slope = (current_z - neighbor_z) / distance
                    
                    if slope > max_slope:
                        max_slope = slope
                        max_dir = dir_idx
                
                flow_direction[i, j] = max_dir
        
        return flow_direction
    
    def visualize_analysis(self, save_path=None):
        """生成综合地形分析可视化"""
        fig = plt.figure(figsize=(18, 12))
        
        # 1. 原始DEM
        ax1 = plt.subplot(2, 4, 1)
        im1 = ax1.imshow(self.dem_data, cmap='terrain')
        plt.colorbar(im1, ax=ax1, label='高程 (m)')
        ax1.set_title('数字高程模型 (DEM)')
        
        # 2. 坡度
        ax2 = plt.subplot(2, 4, 2)
        slope = self.calculate_slope()
        im2 = ax2.imshow(slope, cmap='YlOrRd')
        plt.colorbar(im2, ax=ax2, label='坡度 (度)')
        ax2.set_title('坡度分析')
        
        # 3. 坡向
        ax3 = plt.subplot(2, 4, 3)
        aspect = self.calculate_aspect()
        im3 = ax3.imshow(aspect, cmap='hsv', vmin=0, vmax=360)
        plt.colorbar(im3, ax=ax3, label='坡向 (度)')
        ax3.set_title('坡向分析')
        
        # 4. 剖面曲率
        ax4 = plt.subplot(2, 4, 4)
        profile_curv, _ = self.calculate_curvature()
        im4 = ax4.imshow(profile_curv, cmap='RdBu_r', vmin=-0.01, vmax=0.01)
        plt.colorbar(im4, ax=ax4, label='曲率')
        ax4.set_title('剖面曲率')
        
        # 5. 粗糙度
        ax5 = plt.subplot(2, 4, 5)
        roughness = self.calculate_roughness()
        im5 = ax5.imshow(roughness, cmap='Greys')
        plt.colorbar(im5, ax=ax5, label='粗糙度')
        ax5.set_title('地形粗糙度')
        
        # 6. TPI
        ax6 = plt.subplot(2, 4, 6)
        tpi = self.calculate_tpi()
        im6 = ax6.imshow(tpi, cmap='RdBu_r')
        plt.colorbar(im6, ax=ax6, label='TPI')
        ax6.set_title('地形位置指数')
        
        # 7. 地形分类
        ax7 = plt.subplot(2, 4, 7)
        landform, class_names = self.classify_landform()
        im7 = ax7.imshow(landform, cmap='Set3')
        plt.colorbar(im7, ax=ax7, label='类型', ticks=range(7))
        ax7.set_title('地形分类')
        
        # 8. 水流方向
        ax8 = plt.subplot(2, 4, 8)
        flow_dir = self.calculate_flow_direction()
        im8 = ax8.imshow(flow_dir, cmap='twilight', vmin=0, vmax=7)
        plt.colorbar(im8, ax=ax8, label='方向码')
        ax8.set_title('水流方向')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"分析结果已保存到: {save_path}")
        
        return plt


def generate_sample_terrain(size=200):
    """生成复杂的示例地形"""
    x = np.linspace(-10, 10, size)
    y = np.linspace(-10, 10, size)
    X, Y = np.meshgrid(x, y)
    
    # 组合多个地形特征
    Z = (
        200 * np.exp(-(X**2 + Y**2) / 20) +  # 主山峰
        100 * np.exp(-((X-4)**2 + (Y-3)**2) / 10) +  # 次山峰
        80 * np.exp(-((X+3)**2 + (Y+4)**2) / 8) +  # 小山
        -50 * np.exp(-((X-1)**2 + (Y+2)**2) / 5) +  # 谷地
        30 * np.sin(X/2) * np.cos(Y/2) +  # 起伏
        10 * np.random.randn(size, size)  # 噪声
    )
    
    # 平滑处理
    Z = ndimage.gaussian_filter(Z, sigma=1)
    
    return Z


def main():
    """主函数"""
    print("=" * 70)
    print("高级地形分析示例")
    print("=" * 70)
    print("\n展示地形数据制图的核心分析功能：")
    print("• 坡度与坡向分析")
    print("• 地形曲率计算")
    print("• 地形粗糙度与位置指数")
    print("• 地形自动分类")
    print("• 水流方向分析")
    print("\n正在生成地形数据...\n")
    
    # 生成示例地形
    dem = generate_sample_terrain(size=150)
    
    # 创建分析器
    analyzer = TerrainAnalyzer(dem, cell_size=30)
    
    print("正在执行地形分析...")
    
    # 生成可视化
    analyzer.visualize_analysis(save_path='advanced_terrain_analysis.png')
    
    print("\n✓ 分析完成！")
    print("\n这些分析功能说明了地形数据制图的核心价值：")
    print("1. 提供多维度地形特征信息")
    print("2. 支持科学决策和规划")
    print("3. 实现自动化地形分类")
    print("4. 为水文、生态等研究提供基础")
    
    plt.show()


if __name__ == "__main__":
    main()
