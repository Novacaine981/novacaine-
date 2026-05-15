import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import numpy as np
from PIL import Image
import os
from datetime import datetime, timedelta
import defect_data_manager
import torch
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import matplotlib
import matplotlib.dates as mdates
import plotly.express as px
import plotly.graph_objects as go

# 设置Matplotlib使用支持中文的字体
matplotlib.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
matplotlib.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

torch.classes.__path__ = []
defect_manager = defect_data_manager.DefectDataManager()

# 导入模型模块
import yolov11_model

# 使用缓存资源加载模型
@st.cache_resource
def load_cached_model():
    return yolov11_model.load_model()

# 配置Streamlit页面
st.set_page_config(page_title="IPDDS：工业产品缺陷检测", layout="centered", page_icon="🔍")

# 设置黑色背景
st.markdown(
    """
    <style>
    .stApp {
        background-color: #000000;
        color: #ffffff;
    }
    .stMetric {
        background-color: #333333;
        border-radius: 10px;
        padding: 20px;
        text-align: center;
    }
    .stMetric label {
        color: #ffffff !important;
        font-size: 18px !important;
    }
    .stMetric div {
        color: #ffffff !important;
        font-size: 24px !important;
        font-weight: bold !important;
    }
    .confidence-metric {
        background-color: #222222;
        border-radius: 10px;
        padding: 15px;
        text-align: center;
        margin: 5px;
    }
    .confidence-label {
        color: #cccccc !important;
        font-size: 14px !important;
    }
    .confidence-value {
        color: #ffffff !important;
        font-size: 20px !important;
        font-weight: bold !important;
    }
    .pie-chart-container {
        background-color: #333333;
        border-radius: 10px;
        padding: 20px;
    }
    .pie-chart-title {
        text-align: center;
        font-size: 18px;
        color: #ffffff;
        margin-bottom: 15px;
    }
    .percent-card {
        background-color: #444444;
        border-radius: 8px;
        padding: 10px;
        text-align: center;
        margin: 5px;
    }
    .percent-label {
        font-size: 14px;
        color: #cccccc;
    }
    .percent-value {
        font-size: 24px;
        font-weight: bold;
        color: #ffffff;
    }
    .time-series-container {
        background-color: #333333;
        border-radius: 10px;
        padding: 20px;
        margin-top: 20px;
    }
    .time-series-title {
        text-align: center;
        font-size: 18px;
        color: #ffffff;
        margin-bottom: 15px;
    }
    .time-controls {
        display: flex;
        justify-content: space-between;
        margin-bottom: 15px;
    }
    .time-control-label {
        font-size: 16px;
        color: #ffffff;
        margin-right: 10px;
    }
    .plotly-chart-container {
        background-color: #333333;
        border-radius: 10px;
        padding: 20px;
        margin-bottom: 20px;
    }
    .time-axis-label {
        font-size: 12px;
        color: #ffffff;
        text-align: center;
        margin-top: 5px;
    }
    .defect-chart-title {
        text-align: center;
        color: white;
        font-size: 16px;
        margin: 10px 0;
    }
    .tab-content {
        padding: 10px;
    }
    .scatter-plot-container {
        background-color: #333333;
        border-radius: 10px;
        padding: 20px;
        margin-top: 20px;
    }
    .scatter-plot-title {
        text-align: center;
        font-size: 18px;
        color: #ffffff;
        margin-bottom: 15px;
    }
    .defect-rectangle {
        opacity: 0.5;
        stroke-width: 2;
        stroke: white;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# 初始化会话状态
if 'captured_image' not in st.session_state:
    st.session_state.captured_image = None
if 'capture_message' not in st.session_state:
    st.session_state.capture_message = None
if 'save_message' not in st.session_state:
    st.session_state.save_message = None
if 'detection_results' not in st.session_state:
    st.session_state.detection_results = None
if 'duration_minutes' not in st.session_state:
    st.session_state.duration_minutes = 30
if 'interval_minutes' not in st.session_state:
    st.session_state.interval_minutes = 5

class FrameCaptureTransformer(VideoTransformerBase):
    """视频帧捕获转换器"""
    def __init__(self):
        self.frame = None
    
    def recv(self, frame):
        """接收并存储视频帧"""
        img = frame.to_ndarray(format="bgr24")
        self.frame = img
        return frame

def show_first_row_first_column():
    """显示实时视频流组件"""
    st.markdown("<center><h4 style='color: white;'>实时视频</h4></center>", unsafe_allow_html=True)
    return webrtc_streamer(
        key="iriun-webcam",
        video_processor_factory=FrameCaptureTransformer,
        media_stream_constraints={
            "video": {"width": {"ideal": 1280}, "height": {"ideal": 720}},
            "audio": False
        },
        async_processing=True
    )

def show_first_row_second_column():
    """显示已拍摄画面和操作按钮"""
    st.markdown("<center><h3 style='color: white;'>已拍摄的画面</h3></center>", unsafe_allow_html=True)
    image_placeholder = st.empty()
    
    # 显示当前图像（原始或标注后）
    if st.session_state.captured_image is not None:
        if st.session_state.detection_results is not None:
            image_placeholder.image(st.session_state.detection_results, use_container_width=True)
        else:
            image_placeholder.image(st.session_state.captured_image, use_container_width=True)
    
    # 显示操作消息
    if st.session_state.capture_message:
        st.success(st.session_state.capture_message)
    if st.session_state.save_message:
        st.success(st.session_state.save_message)
    
    # 按钮布局
    col1, col2, col3 = st.columns(3)
    
    with col1:
        if st.button("📸 拍摄", use_container_width=True, type="primary"):
            return "capture"
    
    with col2:
        disabled = st.session_state.captured_image is None
        if st.button("💾 保存", disabled=disabled, use_container_width=True, type="primary"):
            return "save"
    
    with col3:
        disabled = st.session_state.captured_image is None
        if st.button("🔍 识别", disabled=disabled, use_container_width=True, type="primary"):
            return "detect"
    
    return None

def show_first_row():
    """页面第一行布局（视频流+控制面板）"""
    col1, col2 = st.columns(2)
    
    with col1:
        webrtc_ctx = show_first_row_first_column()
    
    with col2:
        button_action = show_first_row_second_column()
    
    # 处理拍摄按钮事件
    if button_action == "capture" and webrtc_ctx and webrtc_ctx.video_transformer:
        try:
            img = webrtc_ctx.video_transformer.frame
            if img is not None:
                # 转换图像格式并存储
                rgb_img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                st.session_state.captured_image = rgb_img
                st.session_state.detection_results = None
                
                # 更新状态消息
                st.session_state.capture_message = "📸 画面已拍摄"
                st.session_state.save_message = None
                st.rerun()
        except Exception as e:
            st.error(f"拍摄失败: {str(e)}")
    
    # 处理保存按钮事件
    elif button_action == "save" and st.session_state.captured_image is not None:
        os.makedirs("image", exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"image/product_{timestamp}.png"
        
        # 保存当前显示的图像
        if st.session_state.detection_results is not None:
            Image.fromarray(st.session_state.detection_results).save(filename)
        else:
            Image.fromarray(st.session_state.captured_image).save(filename)
        
        # 更新状态消息
        st.session_state.save_message = "💾 图片已保存"
        st.session_state.capture_message = None
        st.rerun()
    
    # 处理识别按钮事件
    elif button_action == "detect" and st.session_state.captured_image is not None:
        try:
            # 加载模型进行预测
            model = load_cached_model()
            annotated_img, results = yolov11_model.predict_single_image(model, st.session_state.captured_image)
            st.session_state.detection_results = annotated_img
            
            # 处理检测结果
            if results:
                defect_records = []
                for box in results[0].boxes:
                    # 提取缺陷信息
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    conf = box.conf.item()
                    cls_id = int(box.cls.item())
                    cls_name = model.names[cls_id]
                    
                    defect_records.append({
                        'type': cls_name,
                        'confidence': conf,
                        'x1': x1,
                        'y1': y1,
                        'x2': x2,
                        'y2': y2,
                        '时间': datetime.now().strftime("%Y-%m-%d %H:%M:%S")  # 确保添加当前时间戳
                    })
                
                # 保存缺陷记录
                defect_manager.add_defect_records(defect_records)
                defect_manager.save_defect_data()
            
            # 更新状态消息
            st.session_state.capture_message = "🔍 图像已识别"
            st.session_state.save_message = None
            st.rerun()
        except Exception as e:
            st.error(f"识别失败: {str(e)}")

def load_defect_data():
    """加载缺陷数据"""
    try:
        # 如果数据文件存在，读取数据
        if os.path.exists("defect_data.csv"):
            df = pd.read_csv("defect_data.csv")
            # 转换时间列为datetime类型
            if '时间' in df.columns:
                df['时间'] = pd.to_datetime(df['时间'])
            return df
        # 如果文件不存在，创建空DataFrame
        return pd.DataFrame(columns=['时间', '类型', '置信度', 'x1', 'y1', 'x2', 'y2'])
    except Exception as e:
        st.error(f"加载缺陷数据失败: {str(e)}")
        return pd.DataFrame(columns=['时间', '类型', '置信度', 'x1', 'y1', 'x2', 'y2'])

def create_time_series_chart(defect_data, defect_type, start_time, end_time, interval, color):
    """创建时间序列图表"""
    # 筛选指定时间范围内的缺陷
    filtered_defects = defect_data[
        (defect_data['类型'].str.contains(defect_type, case=False)) & 
        (defect_data['时间'] >= start_time) & 
        (defect_data['时间'] <= end_time)
    ]
    
    if not filtered_defects.empty:
        # 创建时间区间列
        filtered_defects.loc[:, '时间区间'] = filtered_defects['时间'].apply(
            lambda x: x.replace(minute=(x.minute // interval) * interval, second=0, microsecond=0))
        
        # 按时间区间分组计数
        time_series = filtered_defects.groupby('时间区间').size().reset_index(name='数量')
        
        # 创建完整的时间范围
        full_range = pd.date_range(
            start=start_time.replace(minute=(start_time.minute // interval) * interval, second=0, microsecond=0),
            end=end_time.replace(minute=(end_time.minute // interval) * interval, second=0, microsecond=0),
            freq=f'{interval}T'
        )
        
        # 将分组结果与完整时间范围合并
        time_series = time_series.set_index('时间区间').reindex(full_range, fill_value=0).reset_index()
        time_series.rename(columns={'index': '时间区间'}, inplace=True)
        
        # 格式化显示时间
        time_series['显示时间'] = time_series['时间区间'].dt.strftime('%H:%M')
        
        # 创建柱状图
        fig = px.bar(
            time_series,
            x='显示时间',
            y='数量',
            title='',
            labels={'显示时间': '时间', '数量': '缺陷数量'},
            color_discrete_sequence=[color]
        )
        
        # 更新图表布局
        fig.update_layout(
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font_color='white',
            xaxis_title='',
            yaxis_title='缺陷数量',
            hovermode='x unified',
            margin=dict(l=20, r=20, t=30, b=50),
            xaxis=dict(
                tickmode='array',
                tickvals=time_series['显示时间'],
                ticktext=time_series['显示时间'],
                tickangle=45
            ),
            yaxis=dict(
                range=[0, max(time_series['数量']) + 1 if max(time_series['数量']) > 0 else 1]
            ),
            showlegend=False
        )
        
        return fig
    return None

def format_confidence(conf):
    """格式化置信度显示"""
    if pd.isna(conf):
        return "N/A"
    return f"{conf:.2%}"

def create_defect_scatter_plot(defect_data):
    """创建缺陷坐标散点图"""
    if not defect_data.empty:
        # 为每种缺陷类型分配颜色
        color_map = {
            'dirt': '#FF7F0E',  # 橙色
            'scratch': '#1F77B4',  # 蓝色
            'hole': '#2CA02C',  # 绿色
            'cap': '#D62728'  # 红色
        }
        
        # 创建散点图
        fig = go.Figure()
        
        # 添加每种缺陷类型的点
        for defect_type, color in color_map.items():
            type_data = defect_data[defect_data['类型'].str.contains(defect_type, case=False)]
            if not type_data.empty:
                # 添加矩形框的四个角点
                fig.add_trace(go.Scatter(
                    x=type_data['x1'],
                    y=type_data['y1'],
                    mode='markers',
                    name=f'{defect_type} (左上)',
                    marker=dict(color=color, size=8),
                    hovertext=type_data.apply(lambda row: f"类型: {row['类型']}<br>置信度: {row['置信度']:.2%}<br>时间: {row['时间']}", axis=1)
                ))
                fig.add_trace(go.Scatter(
                    x=type_data['x2'],
                    y=type_data['y1'],
                    mode='markers',
                    name=f'{defect_type} (右上)',
                    marker=dict(color=color, size=8),
                    hovertext=type_data.apply(lambda row: f"类型: {row['类型']}<br>置信度: {row['置信度']:.2%}<br>时间: {row['时间']}", axis=1)
                ))
                fig.add_trace(go.Scatter(
                    x=type_data['x1'],
                    y=type_data['y2'],
                    mode='markers',
                    name=f'{defect_type} (左下)',
                    marker=dict(color=color, size=8),
                    hovertext=type_data.apply(lambda row: f"类型: {row['类型']}<br>置信度: {row['置信度']:.2%}<br>时间: {row['时间']}", axis=1)
                ))
                fig.add_trace(go.Scatter(
                    x=type_data['x2'],
                    y=type_data['y2'],
                    mode='markers',
                    name=f'{defect_type} (右下)',
                    marker=dict(color=color, size=8),
                    hovertext=type_data.apply(lambda row: f"类型: {row['类型']}<br>置信度: {row['置信度']:.2%}<br>时间: {row['时间']}", axis=1)
                ))
                
                # 添加矩形框
                for _, row in type_data.iterrows():
                    fig.add_shape(
                        type="rect",
                        x0=row['x1'], y0=row['y1'],
                        x1=row['x2'], y1=row['y2'],
                        line=dict(color=color, width=2),
                        fillcolor=color,
                        opacity=0.2,
                        layer="below"
                    )
        
        # 更新图表布局
        fig.update_layout(
            title='缺陷位置分布',
            xaxis_title='X坐标',
            yaxis_title='Y坐标',
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='white'),
            legend=dict(
                orientation="h",
                yanchor="bottom",
                y=1.02,
                xanchor="right",
                x=1
            ),
            hovermode='closest'
        )
        
        # 反转Y轴，因为图像坐标原点在左上角
        fig.update_yaxes(autorange="reversed")
        
        return fig
    return None

def show_second_row():
    """页面第二行布局（缺陷统计信息）"""
    st.divider()
    
    # 读取缺陷数据并统计
    try:
        # 直接加载CSV文件
        defect_data = load_defect_data()
        
        if not defect_data.empty:
            # 统计各类缺陷数量和置信度平均值
            cap_count = len(defect_data[defect_data['类型'].str.contains('cap', case=False)])
            dirt_count = len(defect_data[defect_data['类型'].str.contains('dirt', case=False)])
            scratch_count = len(defect_data[defect_data['类型'].str.contains('scratch', case=False)])
            hole_count = len(defect_data[defect_data['类型'].str.contains('hole', case=False)])
            
            # 计算各类缺陷的置信度平均值
            dirt_avg_conf = defect_data[defect_data['类型'].str.contains('dirt', case=False)]['置信度'].mean()
            scratch_avg_conf = defect_data[defect_data['类型'].str.contains('scratch', case=False)]['置信度'].mean()
            hole_avg_conf = defect_data[defect_data['类型'].str.contains('hole', case=False)]['置信度'].mean()
            
            # 创建三行布局
            row1 = st.columns(4)  # 第一行：缺陷数量统计
            row2 = st.columns(3)  # 第二行：置信度平均值
            
            # 第一行：各类缺陷数量统计
            with row1[0]:
                st.markdown(f"<div class='stMetric'><label>瓶盖缺陷</label><div>{cap_count}</div></div>", unsafe_allow_html=True)
            with row1[1]:
                st.markdown(f"<div class='stMetric'><label>污渍缺陷</label><div>{dirt_count}</div></div>", unsafe_allow_html=True)
            with row1[2]:
                st.markdown(f"<div class='stMetric'><label>划痕缺陷</label><div>{scratch_count}</div></div>", unsafe_allow_html=True)
            with row1[3]:
                st.markdown(f"<div class='stMetric'><label>孔洞缺陷</label><div>{hole_count}</div></div>", unsafe_allow_html=True)
            
            # 第二行：置信度平均值
            with row2[0]:
                st.markdown(
                    f"<div class='confidence-metric'>"
                    f"<div class='confidence-label'>污渍平均置信度</div>"
                    f"<div class='confidence-value'>{format_confidence(dirt_avg_conf)}</div>"
                    f"</div>", 
                    unsafe_allow_html=True
                )
            with row2[1]:
                st.markdown(
                    f"<div class='confidence-metric'>"
                    f"<div class='confidence-label'>划痕平均置信度</div>"
                    f"<div class='confidence-value'>{format_confidence(scratch_avg_conf)}</div>"
                    f"</div>", 
                    unsafe_allow_html=True
                )
            with row2[2]:
                st.markdown(
                    f"<div class='confidence-metric'>"
                    f"<div class='confidence-label'>孔洞平均置信度</div>"
                    f"<div class='confidence-value'>{format_confidence(hole_avg_conf)}</div>"
                    f"</div>", 
                    unsafe_allow_html=True
                )
            
            # 添加饼状图部分
            st.divider()
            st.markdown("<center><h3 style='color: white;'>各种缺陷统计</h3></center>", unsafe_allow_html=True)
            
            # 计算三种缺陷的总数（排除瓶盖）
            total_defects = dirt_count + scratch_count + hole_count
            
            if total_defects > 0:
                # 计算百分比
                dirt_percent = (dirt_count / total_defects) * 100
                scratch_percent = (scratch_count / total_defects) * 100
                hole_percent = (hole_count / total_defects) * 100
                
                # 创建饼状图
                fig, ax = plt.subplots(figsize=(6, 6))
                labels = ['污渍缺陷', '划痕缺陷', '孔洞缺陷']
                sizes = [dirt_count, scratch_count, hole_count]
                colors = ['#ff9999', '#66b3ff', '#99ff99']
                explode = (0.1, 0, 0)  # 突出显示污渍缺陷
                
                # 绘制饼图
                ax.pie(sizes, explode=explode, labels=labels, colors=colors, 
                       autopct='%1.1f%%', shadow=True, startangle=90)
                ax.axis('equal')  # 确保饼图是圆形
                
                # 设置背景透明
                fig.patch.set_alpha(0.0)
                ax.set_facecolor('none')
                
                # 在Streamlit中显示饼图
                col1, col2 = st.columns([1, 1])
                
                with col1:
                    st.markdown("<div class='pie-chart-container'>", unsafe_allow_html=True)
                    st.markdown("<div class='pie-chart-title'>缺陷分布比例</div>", unsafe_allow_html=True)
                    st.pyplot(fig)
                    st.markdown("</div>", unsafe_allow_html=True)
                
                with col2:
                    # 显示百分比卡片
                    st.markdown("<div style='margin-top: 50px;'>", unsafe_allow_html=True)
                    
                    # 污渍缺陷百分比
                    st.markdown(
                        f"<div class='percent-card'>"
                        f"<div class='percent-label'>污渍总数</div>"
                        f"<div class='percent-value'>{dirt_percent:.1f}%</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                    
                    # 划痕缺陷百分比
                    st.markdown(
                        f"<div class='percent-card'>"
                        f"<div class='percent-label'>划痕总数</div>"
                        f"<div class='percent-value'>{scratch_percent:.1f}%</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                    
                    # 孔洞缺陷百分比
                    st.markdown(
                        f"<div class='percent-card'>"
                        f"<div class='percent-label'>孔洞总数</div>"
                        f"<div class='percent-value'>{hole_percent:.1f}%</div>"
                        f"</div>",
                        unsafe_allow_html=True
                    )
                    
                    st.markdown("</div>", unsafe_allow_html=True)
            else:
                st.info("暂无非瓶盖类缺陷数据")
            
            # 添加缺陷坐标散点图
            st.divider()
            st.markdown("<div class='scatter-plot-container'>", unsafe_allow_html=True)
            st.markdown("<div class='scatter-plot-title'>缺陷位置分布</div>", unsafe_allow_html=True)
            
            scatter_fig = create_defect_scatter_plot(defect_data)
            if scatter_fig:
                st.plotly_chart(scatter_fig, use_container_width=True)
            else:
                st.info("暂无缺陷位置数据")
            st.markdown("</div>", unsafe_allow_html=True)
            
            # 添加时间序列图表部分
            st.divider()
            st.markdown("<div class='time-series-container'>", unsafe_allow_html=True)
            
            # 标题和统计信息
            st.markdown("<div class='time-series-title'>缺陷时间分布</div>", unsafe_allow_html=True)
            
            # 时间控制面板
            col1, col2 = st.columns(2)
            with col1:
                st.markdown("<div class='time-controls'>", unsafe_allow_html=True)
                st.markdown("<span class='time-control-label'>统计时长：</span>", unsafe_allow_html=True)
                duration = st.selectbox(
                    "统计时长（分钟）",
                    options=[15, 30, 60, 120],
                    index=1,
                    label_visibility="collapsed",
                    key="duration_select"
                )
                st.session_state.duration_minutes = duration
                st.markdown("</div>", unsafe_allow_html=True)
            
            with col2:
                st.markdown("<div class='time-controls'>", unsafe_allow_html=True)
                st.markdown("<span class='time-control-label'>统计间隔：</span>", unsafe_allow_html=True)
                interval = st.selectbox(
                    "统计间隔（分钟）",
                    options=[1, 5, 10, 15],
                    index=1,
                    label_visibility="collapsed",
                    key="interval_select"
                )
                st.session_state.interval_minutes = interval
                st.markdown("</div>", unsafe_allow_html=True)
            
            # 计算时间范围
            end_time = datetime.now()
            start_time = end_time - timedelta(minutes=duration)
            
            # 使用标签页展示不同类型的缺陷时间分布
            tab1, tab2, tab3 = st.tabs(["污渍缺陷", "划痕缺陷", "孔洞缺陷"])
            
            with tab1:
                st.markdown("<div class='defect-chart-title'>污渍统计</div>", unsafe_allow_html=True)
                dirt_fig = create_time_series_chart(defect_data, 'dirt', start_time, end_time, interval, '#FF7F0E')
                if dirt_fig:
                    st.markdown("<div class='plotly-chart-container'>", unsafe_allow_html=True)
                    st.plotly_chart(dirt_fig, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.info("指定时间范围内无污渍缺陷数据")
            
            with tab2:
                st.markdown("<div class='defect-chart-title'>划痕统计</div>", unsafe_allow_html=True)
                scratch_fig = create_time_series_chart(defect_data, 'scratch', start_time, end_time, interval, '#1F77B4')
                if scratch_fig:
                    st.markdown("<div class='plotly-chart-container'>", unsafe_allow_html=True)
                    st.plotly_chart(scratch_fig, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.info("指定时间范围内无划痕缺陷数据")
            
            with tab3:
                st.markdown("<div class='defect-chart-title'>孔洞统计</div>", unsafe_allow_html=True)
                hole_fig = create_time_series_chart(defect_data, 'hole', start_time, end_time, interval, '#2CA02C')
                if hole_fig:
                    st.markdown("<div class='plotly-chart-container'>", unsafe_allow_html=True)
                    st.plotly_chart(hole_fig, use_container_width=True)
                    st.markdown("</div>", unsafe_allow_html=True)
                else:
                    st.info("指定时间范围内无孔洞缺陷数据")
            
            st.markdown("</div>", unsafe_allow_html=True)
        else:
            st.info("暂无缺陷检测数据")
    except Exception as e:
        st.error(f"处理缺陷数据失败: {str(e)}")

def show_main_page():
    """主页面布局"""
    show_first_row()
    show_second_row()

# 启动应用
show_main_page()