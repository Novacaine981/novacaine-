import os
import pandas as pd
from datetime import datetime, timedelta

class DefectDataManager():
    """管理缺陷检测数据的存储和统计"""
    
    def __init__(self):
        self.DEFECT_DATA_FILENAME = 'defect_data.csv'
        self.COLUMN_NAMES = ['时间', '类型', '置信度', 'x1', 'y1', 'x2', 'y2']
        
        # 检查并加载数据文件
        if os.path.isfile(self.DEFECT_DATA_FILENAME):
            self.defect_data = pd.read_csv(self.DEFECT_DATA_FILENAME)
            # 将dirty统一转换为dirt
            self.defect_data['类型'] = self.defect_data['类型'].replace('dirty', 'dirt')
        else:
            self.defect_data = pd.DataFrame(columns=self.COLUMN_NAMES)
    
    def add_defect_records(self, records):
        # 添加带时间戳的新缺陷记录
        current_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        new_records = []
        for record in records:
            new_record = {
                '时间': current_time,
                '类型': record['type'],
                '置信度': record['confidence'],
                'x1': record['x1'],
                'y1': record['y1'],
                'x2': record['x2'],
                'y2': record['y2']
            }
            new_records.append(new_record)
        
        # 合并到数据集
        new_df = pd.DataFrame(new_records, columns=self.COLUMN_NAMES)
        if not new_df.empty:
            if self.defect_data.empty:
                self.defect_data = new_df
            else:
                self.defect_data = pd.concat([self.defect_data, new_df], ignore_index=True)
    
    def save_defect_data(self):
        # 保存数据到CSV文件
        self.defect_data.to_csv(self.DEFECT_DATA_FILENAME, index=False)

    def get_inspection_count(self):
        # 获取唯一检测时间点数量
        return self.defect_data['时间'].nunique()

    def get_total_defect_count(self):
        # 获取所有缺陷总数
        defect_data = self.defect_data.query('类型 in ["dirt", "scratch"]')  # 修改为dirt
        return len(defect_data)
    
    def get_cap_count(self):
        # 获取瓶盖检测数量
        return self.defect_data.query('类型=="cap"')['置信度'].count()
    
    def get_dirt_count(self):  # 修改为dirt
        # 获取污渍缺陷数量
        return self.defect_data.query('类型=="dirt"')['置信度'].count()  # 修改为dirt
    
    def get_scratch_count(self):
        # 获取划痕缺陷数量
        return self.defect_data.query('类型=="scratch"')['置信度'].count()
    
    def get_dirt_in_timerange(self, start_ts, end_ts, freq):  # 修改为dirt
        # 获取时间范围内的污渍统计数据
        if not pd.api.types.is_datetime64_any_dtype(self.defect_data['时间']):
            self.defect_data['时间'] = pd.to_datetime(self.defect_data['时间'])
        time_mask = (self.defect_data['时间'] >= start_ts) & (self.defect_data['时间'] <= end_ts)
        type_mask = (self.defect_data['类型'] == "dirt")  # 修改为dirt
        filtered = self.defect_data[time_mask & type_mask]
        return filtered.groupby(pd.Grouper(key='时间', freq=freq))['类型'].count()
    
    def get_scratch_in_timerange(self, start_ts, end_ts, freq):
        # 获取时间范围内的划痕统计数据
        if not pd.api.types.is_datetime64_any_dtype(self.defect_data['时间']):
            self.defect_data['时间'] = pd.to_datetime(self.defect_data['时间'])
        time_mask = (self.defect_data['时间'] >= start_ts) & (self.defect_data['时间'] <= end_ts)
        type_mask = (self.defect_data['类型'] == "scratch")
        filtered = self.defect_data[time_mask & type_mask]
        return filtered.groupby(pd.Grouper(key='时间', freq=freq))['类型'].count()

if __name__ == "__main__":
    # 测试代码
    defect_data_manager = DefectDataManager()
    start_ts = datetime.now() - timedelta(days=2)
    end_ts = datetime.now()
    t = defect_data_manager.get_dirt_in_timerange(start_ts, end_ts, '5min')  # 修改为dirt
    defect_data_manager.save_defect_data()