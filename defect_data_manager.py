import os
import pandas as pd
from datetime import datetime

class DefectDataManager():
    def __init__(self):
        self.DEFECT_DATA_FILENAME = 'defect_data.csv'
        # 更新列名以匹配图片1.png中的格式
        self.COLUMN_NAMES = ['图片路径', '时间', '类型', '置信度', 'x1', 'y1', 'x2', 'y2']
        
        if os.path.isfile(self.DEFECT_DATA_FILENAME):
            self.defect_data = pd.read_csv(self.DEFECT_DATA_FILENAME)
        else:
            self.defect_data = pd.DataFrame(columns=self.COLUMN_NAMES)
    
    def add_defect_data(self, image_path, defect_type, confidence, bbox):
        """
        添加缺陷数据到DataFrame
        
        参数:
            image_path: 图片路径
            defect_type: 缺陷类型(str)
            confidence: 置信度(float)
            bbox: 边界框坐标(tuple/list) - (x1, y1, x2, y2)
        """
        # 获取当前时间
        current_time = datetime.now().strftime("%Y/%m/%d %H:%M")
        
        # 创建新记录 - 按照图片1.png中的格式
        new_record = {
            '图片路径': image_path,
            '时间': current_time,
            '类型': defect_type,
            '置信度': confidence,
            'x1': bbox[0],
            'y1': bbox[1],
            'x2': bbox[2],
            'y2': bbox[3]
        }
        
        # 添加到DataFrame
        self.defect_data = pd.concat([
            self.defect_data,
            pd.DataFrame([new_record])
        ], ignore_index=True)
    
    def save_defect_data(self):
        """保存缺陷数据到CSV文件"""
        self.defect_data.to_csv(self.DEFECT_DATA_FILENAME, index=False, sep='\t')  # 使用制表符分隔符
        print(f"缺陷数据已保存到 {self.DEFECT_DATA_FILENAME}")

if __name__ == "__main__":
    # 测试代码
    defect_data_manager = DefectDataManager()
    
    # 添加测试数据 - 模拟图片1.png中的格式
    defect_data_manager.add_defect_data(
        image_path="images/original/2024-05-27-15-00-00-orig.jpg",
        defect_type="cap",
        confidence=0.940852,
        bbox=(169, 446, 401, 401)
    )
    
    defect_data_manager.add_defect_data(
        image_path="images/original/2024-05-27-15-00-00-orig.jpg",
        defect_type="dirt",
        confidence=0.891724,
        bbox=(240, 392, 311, 311)
    )
    
    # 保存数据
    defect_data_manager.save_defect_data()
    print(defect_data_manager.defect_data)