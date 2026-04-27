from setuptools import setup, find_packages

setup(
    name="sign-language-translator",
    version="1.0.0",
    description="Real-Time AI Sign Language Translator using Computer Vision and Deep Learning",
    long_description=open("README.md", encoding="utf-8").read(),
    long_description_content_type="text/markdown",
    author="KKR Gen AI Innovations",
    author_email="info@kkrgenaiinnovations.com",
    url="https://kkrgenaiinnovations.com/",
    license="MIT",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "tensorflow>=2.12.0",
        "opencv-python>=4.7.0",
        "numpy>=1.24.0",
        "scikit-learn>=1.2.0",
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        "tqdm>=4.65.0",
        "pyyaml>=6.0",
    ],
    classifiers=[
        "Programming Language :: Python :: 3",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Scientific/Engineering :: Image Recognition",
    ],
    keywords="sign language, ASL, computer vision, deep learning, CNN, real-time, AI",
)
