#!/usr/bin/env python3
"""
使用镜像源下载 Hugging Face 模型的脚本
解决网络连接问题
"""

import os
import sys
import subprocess


def setup_environment():
    """设置环境变量"""
    # 设置镜像源
    os.environ['HF_ENDPOINT'] = 'https://hf-mirror.com'
    
    # 清除可能的代理设置
    proxy_vars = ['http_proxy', 'https_proxy', 'HTTP_PROXY', 'HTTPS_PROXY','ALL_PROXY','all_proxy']
    for var in proxy_vars:
        if var in os.environ:
            del os.environ[var]
    
    print("🔧 环境设置:")
    print(f"   HF_ENDPOINT: {os.environ.get('HF_ENDPOINT')}")
    print("   代理设置: 已清除")


def download_model():
    """下载模型"""
    # model_id = "lerobot/aloha_mobile_cabinet"
    # local_dir = "./data/lerobot/aloha_mobile_cabinet"
    model_id = "Stanford-ILIAD/prism-qwen25-extra-dinosiglip-224px-0_5b"
    local_dir = "/home/lijiawei/VLA_PROJECTS/vla-adapter/pretrained_models/prism-qwen25-extra-dinosiglip-224px-0_5b"
    
    print(f"\n🚀 开始下载模型: {model_id}")
    print(f"📁 保存到目录: {os.path.abspath(local_dir)}")
    
    try:
        from huggingface_hub import snapshot_download
        
        # 确保目录存在
        os.makedirs(local_dir, exist_ok=True)
        
        # 下载模型
        downloaded_path = snapshot_download(
            repo_id=model_id,
            repo_type="model",#dataset or model
            local_dir=local_dir,
            resume_download=True
        )
        
        print(f"\n✅ 模型下载完成!")
        print(f"📁 保存路径: {downloaded_path}")
        
        # 显示文件列表
        print("\n📋 下载的文件:")
        total_size = 0
        for root, dirs, files in os.walk(downloaded_path):
            for file in files:
                file_path = os.path.join(root, file)
                relative_path = os.path.relpath(file_path, downloaded_path)
                file_size = os.path.getsize(file_path)
                total_size += file_size
                print(f"  - {relative_path} ({file_size:,} bytes)")
        
        print(f"\n📊 总大小: {total_size:,} bytes ({total_size / (1024*1024):.2f} MB)")
        return True
        
    except Exception as e:
        print(f"❌ 下载失败: {e}")
        return False


def main():
    print("=" * 60)
    print("🤗 Hugging Face 模型下载器 (镜像版)")
    print("=" * 60)
    
    # 检查依赖
    try:
        import huggingface_hub
        print(f"📦 huggingface_hub 版本: {huggingface_hub.__version__}")
    except ImportError:
        print("❌ 请先安装 huggingface_hub:")
        print("pip install huggingface_hub")
        sys.exit(1)
    
    # 设置环境
    setup_environment()
    
    # 下载模型
    success = download_model()
    
    if success:
        print("\n🎉 下载成功!")
    else:
        print("\n💥 下载失败!")
        print("\n💡 如果仍然失败，请尝试:")
        print("   1. 检查网络连接")
        print("   2. 手动设置镜像: export HF_ENDPOINT=https://hf-mirror.com")
        print("   3. 使用 git clone 方式下载")
        sys.exit(1)


if __name__ == "__main__":
    main()
