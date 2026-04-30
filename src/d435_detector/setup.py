from setuptools import setup
from glob import glob
import os

package_name = 'd435_detector'

setup(
    name=package_name,
    version='0.0.1',
    packages=[package_name],
    data_files=[
        ('share/ament_index/resource_index/packages',
            ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
        (os.path.join('share', package_name, 'launch'),
            glob(os.path.join('launch', '*.py'))),
    ],
    install_requires=['setuptools', 'opencv-python', 'numpy', 'ultralytics', 'torch', 'torchvision'],
    zip_safe=True,
    maintainer='User',
    maintainer_email='user@example.com',
    description='D435相机的物体检测和深度测量ROS2节点',
    license='Apache License 2.0',
    tests_require=['pytest'],
    entry_points={
        'console_scripts': [
            'd435_detector_node=d435_detector.object_detector:main',
            'd435_detector_mono_node=d435_detector.object_detector_mono:main',
            'd435_detector_fusion_node=d435_detector.object_detector_fusion:main',
            'd435_detector_fusion_standalone_node=d435_detector.object_detector_fusion_standalone:main',
            'rgb_depth_recorder_node=d435_detector.rgb_depth_recorder:main',
            'concentric_detector_node=d435_detector.concentric_detector:main',
            'depth_verify_node=d435_detector.depth_verify:main',
        ],
    },
)
