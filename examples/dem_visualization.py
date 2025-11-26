"""
DEM（数字高程模型）可视化示例

展示地形数据的基本处理和可视化方法，说明地形数据制图的核心功能。
"""

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from mpl_toolkits.mplot3d import Axes3D
import matplotlib.colors as colors


class DEMVisualizer:
    """DEM数据可视化类"""
    
    def __init__(self, dem_data=None):
        """
        初始化DEM可视化器
        
        Args:
            dem_data: DEM数据数组，如果为None则生成示例数据
        """
        if dem_data is None:
            self.dem_data = self._generate_sample_dem()
        else:
            self.dem_data = dem_data
            
    def _generate_sample_dem(self, size=100):
        """生成示例DEM数据（模拟山地地形）"""
        x = np.linspace(-5, 5, size)
        y = np.linspace(-5, 5, size)
        X, Y = np.meshgrid(x, y)
        
        # 组合多个高斯函数模拟复杂地形
        Z = (
            100 * np.exp(-(X**2 + Y**2) / 10) +  # 主峰
            50 * np.exp(-((X-2)**2 + (Y-2)**2) / 5) +  # 次峰
            30 * np.exp(-((X+2)**2 + (Y+1)**2) / 3) +  # 小丘
            20 * np.sin(X) * np.cos(Y)  # 起伏
        )
        
        return Z
    
    def plot_2d_heatmap(self, title="DEM高程热力图"):
        """绘制2D高程热力图"""
        plt.figure(figsize=(10, 8))
        
        im = plt.imshow(self.dem_data, cmap='terrain', origin='lower')
        plt.colorbar(im, label='高程 (m)')
        plt.title(title)
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        
        return plt
    
    def plot_3d_surface(self, title="3D地形表面"):
        """绘制3D地形表面"""
        fig = plt.figure(figsize=(12, 9))
        ax = fig.add_subplot(111, projection='3d')
        
        # 创建网格
        x = np.arange(self.dem_data.shape[1])
        y = np.arange(self.dem_data.shape[0])
        X, Y = np.meshgrid(x, y)
        
        # 绘制表面
        surf = ax.plot_surface(X, Y, self.dem_data, 
                              cmap='terrain',
                              linewidth=0, 
                              antialiased=True,
                              alpha=0.9)
        
        ax.set_xlabel('X坐标')
        ax.set_ylabel('Y坐标')
        ax.set_zlabel('高程 (m)')
        ax.set_title(title)
        
        fig.colorbar(surf, shrink=0.5, aspect=5)
        
        return plt
    
    def plot_contour(self, levels=20, title="等高线图"):
        """绘制等高线图"""
        plt.figure(figsize=(10, 8))
        
        x = np.arange(self.dem_data.shape[1])
        y = np.arange(self.dem_data.shape[0])
        X, Y = np.meshgrid(x, y)
        
        # 绘制填充等高线
        contourf = plt.contourf(X, Y, self.dem_data, levels=levels, cmap='terrain')
        plt.colorbar(contourf, label='高程 (m)')
        
        # 绘制等高线
        contour = plt.contour(X, Y, self.dem_data, levels=levels, colors='black', linewidths=0.5)
        plt.clabel(contour, inline=True, fontsize=8)
        
        plt.title(title)
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        
        return plt
    
    def calculate_slope(self):
        """计算坡度"""
        # 使用梯度计算坡度
        dy, dx = np.gradient(self.dem_data)
        slope = np.sqrt(dx**2 + dy**2)
        
        return slope
    
    def calculate_aspect(self):
        """计算坡向（方位角）"""
        dy, dx = np.gradient(self.dem_data)
        aspect = np.arctan2(dy, dx) * 180 / np.pi
        
        # 转换为0-360度
        aspect = (aspect + 360) % 360
        
        return aspect
    
    def plot_slope_map(self, title="坡度分析图"):
        """绘制坡度图"""
        slope = self.calculate_slope()
        
        plt.figure(figsize=(10, 8))
        im = plt.imshow(slope, cmap='YlOrRd', origin='lower')
        plt.colorbar(im, label='坡度')
        plt.title(title)
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        
        return plt
    
    def plot_aspect_map(self, title="坡向分析图"):
        """绘制坡向图"""
        aspect = self.calculate_aspect()
        
        plt.figure(figsize=(10, 8))
        im = plt.imshow(aspect, cmap='hsv', origin='lower', vmin=0, vmax=360)
        plt.colorbar(im, label='坡向 (度)')
        plt.title(title)
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        
        return plt
    
    def plot_hillshade(self, azimuth=315, altitude=45, title="地形晕渲图"):
        """
        绘制地形晕渲图（山体阴影）
        
        Args:
            azimuth: 光源方位角（度）
            altitude: 光源高度角（度）
        """
        # 转换为弧度
        azimuth = azimuth * np.pi / 180
        altitude = altitude * np.pi / 180
        
        # 计算坡度和坡向
        dy, dx = np.gradient(self.dem_data)
        slope = np.arctan(np.sqrt(dx**2 + dy**2))
        aspect = np.arctan2(dy, dx)
        
        # 计算山体阴影
        shaded = np.sin(altitude) * np.sin(slope) + \
                 np.cos(altitude) * np.cos(slope) * \
                 np.cos(azimuth - aspect)
        
        plt.figure(figsize=(10, 8))
        plt.imshow(shaded, cmap='gray', origin='lower')
        plt.title(title)
        plt.xlabel('X坐标')
        plt.ylabel('Y坐标')
        
        return plt
    
    def generate_complete_analysis(self, save_path=None):
        """生成完整的地形分析报告"""
        fig = plt.figure(figsize=(16, 12))
        
        # 2D高程图
        ax1 = plt.subplot(2, 3, 1)
        im1 = ax1.imshow(self.dem_data, cmap='terrain', origin='lower')
        plt.colorbar(im1, ax=ax1, label='高程 (m)')
        ax1.set_title('DEM高程图')
        
        # 等高线图
        ax2 = plt.subplot(2, 3, 2)
        x = np.arange(self.dem_data.shape[1])
        y = np.arange(self.dem_data.shape[0])
        X, Y = np.meshgrid(x, y)
        contourf = ax2.contourf(X, Y, self.dem_data, levels=15, cmap='terrain')
        plt.colorbar(contourf, ax=ax2, label='高程 (m)')
        ax2.set_title('等高线图')
        
        # 坡度图
        ax3 = plt.subplot(2, 3, 3)
        slope = self.calculate_slope()
        im3 = ax3.imshow(slope, cmap='YlOrRd', origin='lower')
        plt.colorbar(im3, ax=ax3, label='坡度')
        ax3.set_title('坡度分析')
        
        # 坡向图
        ax4 = plt.subplot(2, 3, 4)
        aspect = self.calculate_aspect()
        im4 = ax4.imshow(aspect, cmap='hsv', origin='lower', vmin=0, vmax=360)
        plt.colorbar(im4, ax=ax4, label='坡向 (度)')
        ax4.set_title('坡向分析')
        
        # 山体阴影
        ax5 = plt.subplot(2, 3, 5)
        azimuth = 315 * np.pi / 180
        altitude = 45 * np.pi / 180
        dy, dx = np.gradient(self.dem_data)
        slope_rad = np.arctan(np.sqrt(dx**2 + dy**2))
        aspect_rad = np.arctan2(dy, dx)
        shaded = np.sin(altitude) * np.sin(slope_rad) + \
                 np.cos(altitude) * np.cos(slope_rad) * \
                 np.cos(azimuth - aspect_rad)
        ax5.imshow(shaded, cmap='gray', origin='lower')
        ax5.set_title('地形晕渲')
        
        # 3D视图
        ax6 = plt.subplot(2, 3, 6, projection='3d')
        surf = ax6.plot_surface(X, Y, self.dem_data, 
                               cmap='terrain',
                               linewidth=0, 
                               antialiased=True,
                               alpha=0.9)
        ax6.set_title('3D地形')
        ax6.set_zlabel('高程')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"分析报告已保存到: {save_path}")
        
        return plt


def main():
    """主函数 - 演示地形数据可视化"""
    print("=" * 60)
    print("地形数据制图示例 - DEM可视化与分析")
    print("=" * 60)
    print("\n这个示例展示了地形数据制图在计算机地图制图中的核心功能：")
    print("1. 数字高程模型（DEM）的可视化")
    print("2. 地形分析（坡度、坡向）")
    print("3. 地形渲染（等高线、山体阴影）")
    print("4. 3D地形展示")
    print("\n正在生成地形数据分析...\n")
    
    # 创建可视化器
    visualizer = DEMVisualizer()
    
    # 生成完整分析报告
    visualizer.generate_complete_analysis(save_path='terrain_analysis.png')
    
    print("\n✓ 地形分析完成！")
    print("\n地形数据制图的重要性：")
    print("- 提供空间基础信息")
    print("- 支持多维度地形分析")
    print("- 实现真实感地形渲染")
    print("- 为决策提供科学依据")
    
    # 显示图表
    plt.show()


if __name__ == "__main__":
    main()
