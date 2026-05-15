import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import numpy as np
from PIL import Image
import time
import os
from datetime import datetime
import av
from yolov11_model import load_model, detect_objects, get_model

# 设置页面布局
st.set_page_config(page_title="IPDDS：工业产品缺陷检测", layout="wide", page_icon="🔍")

# 创建全局状态存储捕获的图像
if 'captured_image' not in st.session_state:
    st.session_state.captured_image = None
    st.session_state.last_capture_time = 0
    st.session_state.model_loaded = False
    st.session_state.yolo_model = None

# 自定义视频处理器，用于捕获帧
class FrameCaptureTransformer(VideoTransformerBase):
    def __init__(self):
        self.frame = None
    
    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        self.frame = img
        return frame

# 在Streamlit应用启动时预加载模型
if not st.session_state.model_loaded:
    try:
        # 获取模型实例（会自动加载）
        st.session_state.yolo_model = get_model()
        st.session_state.model_loaded = True
        st.success("✅ YOLOv11模型已成功加载！")
    except Exception as e:
        st.error(f"模型加载失败: {str(e)}")

# 创建两列布局
col = st.columns([5, 5])
with col[0]:
    st.markdown("<center><h3>实时视频监控</h3></center>", unsafe_allow_html=True)
    # 显示摄像头
    webrtc_ctx = webrtc_streamer(
        key="iriun-webcam",
        video_transformer_factory=FrameCaptureTransformer,
        media_stream_constraints={
            "video": {
                "width": {"ideal": 1280},
                "height": {"ideal": 720}
            },
            "audio": False
        },
        async_processing=True
    )

with col[1]:
    # 第二列标题
    st.markdown("<center><h3>检测控制台</h3></center>", unsafe_allow_html=True)
    
    # 添加唯一的实时识别开关
    real_time_detection = st.toggle("实时识别", value=False, key="unique_real_time_detect")
    
    # 创建两列用于按钮布局
    btn_col1, btn_col2 = st.columns(2)
    
    # 拍摄按钮
    with btn_col1:
        capture_btn = st.button("📸 拍摄当前画面", use_container_width=True, key="capture")
    
    # 保存按钮
    with btn_col2:
        save_btn = st.button("💾 保存图片", use_container_width=True, key="save", 
                            disabled=st.session_state.captured_image is None)
    
    # 状态信息
    status = st.empty()
    
    # 拍摄功能
    if capture_btn and webrtc_ctx.video_transformer:
        # 添加防抖机制，防止连续点击
        current_time = time.time()
        if current_time - st.session_state.last_capture_time > 1.0:  # 1秒内只能点击一次
            try:
                # 获取当前帧
                img = webrtc_ctx.video_transformer.frame
                
                if img is not None:
                    # 如果开启了实时识别并且模型已加载
                    if real_time_detection and st.session_state.model_loaded and st.session_state.yolo_model is not None:
                        try:
                            # 进行目标检测（直接使用BGR图像）
                            detected_image = detect_objects(st.session_state.yolo_model, img)
                            # 存储检测后的图像（已经是RGB格式）
                            st.session_state.captured_image = detected_image
                        except Exception as e:
                            st.error(f"❌ 目标检测失败: {str(e)}")
                            # 如果检测失败，存储原始图像（BGR转RGB）
                            st.session_state.captured_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    else:
                        # 没有开启实时识别，存储原始图像（BGR转RGB）
                        st.session_state.captured_image = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    st.session_state.last_capture_time = current_time
                    status.success("✅ 图片已捕获!")
                else:
                    status.warning("⚠️ 无法获取视频帧，请确保摄像头已开启")
            except Exception as e:
                status.error(f"❌ 捕获图像时出错: {str(e)}")
        else:
            status.warning("⚠️ 操作过于频繁，请稍后再试")
    
    # 保存功能
    if save_btn and st.session_state.captured_image is not None:
        # 创建保存目录
        os.makedirs("image", exist_ok=True)
        
        # 生成文件名
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"image/product_{timestamp}.png"
        
        # 保存图像
        Image.fromarray(st.session_state.captured_image).save(filename)
        status.success(f"💾 图片已保存为: {filename}")
    
    # 显示捕获的图像
    st.markdown("<center><h4>捕获的产品图像</h4></center>", unsafe_allow_html=True)
    if st.session_state.captured_image is not None:
        st.image(st.session_state.captured_image, use_container_width=True)
    else:
        st.info("ℹ️ 点击'拍摄当前画面'按钮捕获图像")